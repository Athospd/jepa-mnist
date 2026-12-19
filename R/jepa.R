# LeJEPA for MNIST, in torch for R (Balestriero & LeCun, 2025, arXiv:2511.08544).
#
# Each image is seen through several views: 2 "global" views (the whole digit,
# shifted by up to 2 pixels) and a few "local" views, where blocks of 4 x 4
# patches are hidden. One encoder embeds every view. The JEPA part: each
# view's embedding must predict the centre of the global views' embeddings,
# so the encoder learns what is shared across views (the digit), not pixels.
# On its own, that has a trivial solution: send every image to one point
# (collapse). SIGReg forbids it: it pushes the embeddings of a batch towards
# an isotropic Gaussian. No EMA teacher, no stop-gradient.

# The GPU when there is one (torch's CUDA build), else the CPU.
torch_device <- function() torch::torch_device(if (torch::cuda_is_available()) "cuda" else "cpu")

GRID <- 7L   # the 28 x 28 image as a 7 x 7 grid of patches
PATCH <- 4L  # of 4 x 4 pixels

# n x 28 x 28 pixel mask (1 = visible) for the local views: per image,
# `n_blocks` rectangles of h x w patches on the 7 x 7 grid are hidden (as
# I-JEPA picks its target blocks), each at a random place.
block_mask <- function(n, n_blocks = 3L, sizes = 2:3, device = "cpu") {
  k <- n * n_blocks
  h <- sample(sizes, k, replace = TRUE); w <- sample(sizes, k, replace = TRUE)
  r <- floor(stats::runif(k) * (GRID - h + 1)); c <- floor(stats::runif(k) * (GRID - w + 1))  # 0-based corners
  v <- function(a) torch::torch_tensor(a, device = device)$view(c(n, n_blocks, 1, 1))
  rows <- torch::torch_arange(0, GRID - 1, device = device)$view(c(1, 1, GRID, 1))
  cols <- rows$view(c(1, 1, 1, GRID))
  hidden <- ((rows >= v(r)) & (rows < v(r + h)) & (cols >= v(c)) & (cols < v(c + w)))$any(dim = 2)
  # each patch flag is repeated over its 4 x 4 pixels
  (!hidden)$to(dtype = torch::torch_float())$repeat_interleave(PATCH, dim = 2)$repeat_interleave(PATCH, dim = 3)
}

# Random shift of up to `max_shift` pixels per image, as one batched warp.
shift_images <- function(x, max_shift = 2L) {
  n <- x$size(1)
  s <- matrix(sample(-max_shift:max_shift, 2 * n, replace = TRUE), n) * 2 / 28  # pixels -> grid units
  theta <- torch::torch_tensor(array(c(rep(1, n), rep(0, n), s[, 1], rep(0, n), rep(1, n), s[, 2]), c(n, 3, 2)),
                               dtype = torch::torch_float(), device = x$device)$transpose(2, 3)
  grid <- torch::nnf_affine_grid(theta, c(n, 1, 28, 28), align_corners = FALSE)
  torch::nnf_grid_sample(x$unsqueeze(2), grid, mode = "nearest", padding_mode = "zeros",
                         align_corners = FALSE)$squeeze(2)
}

# A small CNN: 28 x 28 -> 14 -> 7 -> global average -> `dim` numbers.
cnn_encoder <- torch::nn_module(
  initialize = function(dim = 128) {
    conv <- function(i, o) list(torch::nn_conv2d(i, o, 3, padding = 1), torch::nn_batch_norm2d(o), torch::nn_gelu())
    self$net <- do.call(torch::nn_sequential, c(
      conv(1, 32), conv(32, 32), list(torch::nn_max_pool2d(2)),
      conv(32, 64), conv(64, 64), list(torch::nn_max_pool2d(2)),
      conv(64, dim), list(torch::nn_adaptive_avg_pool2d(1), torch::nn_flatten())
    ))
  },
  forward = function(x) self$net(x$unsqueeze(2))
)

# SIGReg: project the batch of embeddings `z` (n x k) onto `slices` random
# directions, and compare each projection's empirical characteristic function
# with the standard normal's, exp(-t^2 / 2) (the Epps-Pulley statistic).
# It is 0 only when every 1-D projection looks N(0, 1).
sigreg <- function(z, slices = 256, knots = 17) {
  a <- torch::torch_randn(z$size(2), slices, device = z$device)
  a <- a / a$norm(dim = 1, keepdim = TRUE)
  t <- torch::torch_linspace(-5, 5, knots, device = z$device)
  phi <- torch::torch_exp(-0.5 * t^2)
  xt <- torch::torch_matmul(z, a)$unsqueeze(3) * t                      # n x slices x knots
  err <- (torch::torch_cos(xt)$mean(dim = 1) - phi)^2 + torch::torch_sin(xt)$mean(dim = 1)^2
  w <- phi * 10 / (knots - 1); w[1] <- w[1] / 2; w[knots] <- w[knots] / 2  # trapezoid rule, weighted
  (err * w)$sum(dim = 2)$mean() * z$size(1)
}

# Train LeJEPA. `x`: n x 28 x 28 in [0, 1]. `lambda` weighs SIGReg against
# the prediction loss; lambda = 0 is a JEPA with nothing against collapse.
# Returns the encoder's weights as plain R arrays (readable without torch
# objects in the store) and the history per epoch: the losses, and the
# health of the embeddings the loss sees (the projector's output), on 1,000
# training images: their spread (mean per-dimension std, 0 when every image
# gets the same embedding) and effective rank (how many directions they use);
# and the spread of the encoder's output, the features evaluated later.
train_lejepa <- function(x, lambda = 0.05, epochs = 10, batch = 256, lr = 2e-3, dim = 128,
                         locals = 4, seed = 1, threads = 8, log = TRUE) {
  set.seed(seed)
  torch::torch_manual_seed(seed)
  torch::torch_set_num_threads(threads)
  device <- torch_device()
  n <- dim(x)[1]
  enc <- cnn_encoder(dim)$to(device = device)
  proj <- torch::nn_sequential(
    torch::nn_linear(dim, 256), torch::nn_batch_norm1d(256), torch::nn_gelu(), torch::nn_linear(256, 64)
  )$to(device = device)
  opt <- torch::optim_adamw(c(enc$parameters, proj$parameters), lr = lr, weight_decay = 0.05)
  steps <- epochs * ceiling(n / batch)
  sched <- torch::lr_one_cycle(opt, max_lr = lr, total_steps = steps)
  probe <- torch::torch_tensor(x[1:min(n, 1000), , , drop = FALSE], dtype = torch::torch_float(), device = device)
  hist <- data.frame(epoch = integer(), loss = numeric(), predict = numeric(), sigreg = numeric(),
                     spread = numeric(), rank = numeric(), spread_encoder = numeric(), seconds = numeric())
  for (ep in seq_len(epochs)) {
    t0 <- Sys.time()
    enc$train(); proj$train()
    perm <- sample.int(n)
    acc <- c(0, 0, 0); nb <- 0
    for (b in split(perm, ceiling(seq_along(perm) / batch))) {
      xb <- torch::torch_tensor(x[b, , , drop = FALSE], dtype = torch::torch_float(), device = device)
      nv <- 2 + locals
      v <- torch::torch_cat(lapply(seq_len(nv), function(i) {
        s <- shift_images(xb)
        if (i > 2) s * block_mask(length(b), device = device) else s
      }))
      z <- proj(enc(v))$reshape(c(nv, length(b), -1))                   # views x images x 64
      center <- z[1:2, , ]$mean(dim = 1)
      pred_loss <- (z - center)$square()$mean()
      sig_loss <- torch::torch_stack(lapply(seq_len(nv), function(i) sigreg(z[i, , ])))$mean()
      loss <- (1 - lambda) * pred_loss + lambda * sig_loss
      opt$zero_grad(); loss$backward(); opt$step(); sched$step()
      acc <- acc + c(loss$item(), pred_loss$item(), sig_loss$item()); nb <- nb + 1
    }
    enc$eval(); proj$eval()
    health <- torch::with_no_grad({
      h <- enc(probe)
      z <- proj(h)
      c(z$std(dim = 1)$mean()$item(), effective_rank(z), h$std(dim = 1)$mean()$item())
    })
    hist[ep, ] <- c(list(ep), as.list(acc / nb), as.list(health), list(as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    if (log) message(sprintf("lambda %.2f epoch %d  loss %.4f  predict %.4f  sigreg %.3f  spread %.4f  rank %.1f  %.0fs",
                             lambda, ep, hist$loss[ep], hist$predict[ep], hist$sigreg[ep], health[1], health[2], hist$seconds[ep]))
  }
  list(weights = lapply(enc$state_dict(), function(w) torch::as_array(w$cpu())),
       config = list(dim = dim), history = hist, device = device$type)
}

# exp(entropy) of the variance shares of the centred rows of `z`: about 1
# when everything lies on a line, k when spread evenly over k directions.
effective_rank <- function(z) {
  s <- torch::linalg_svdvals(z - z$mean(dim = 1, keepdim = TRUE))^2
  p <- s / (s$sum() + 1e-12)
  p <- p[p > 0]
  exp(-(p * p$log())$sum())$item()
}

# Rebuild an encoder from stored weights (weights = NULL: a random one).
load_encoder <- function(weights = NULL, config = list(dim = 128), seed = 1) {
  torch::torch_manual_seed(seed)
  enc <- cnn_encoder(config$dim)
  if (!is.null(weights)) enc$load_state_dict(lapply(weights, torch::torch_tensor))
  enc$to(device = torch_device())$eval()
}

# Embeddings of n x 28 x 28 images, as an n x dim matrix.
embed_images <- function(enc, x, batch = 2000) {
  n <- dim(x)[1]
  out <- lapply(split(seq_len(n), ceiling(seq_len(n) / batch)), function(b) {
    xb <- torch::torch_tensor(x[b, , , drop = FALSE], dtype = torch::torch_float(), device = torch_device())
    torch::with_no_grad(torch::as_array(enc(xb)$cpu()))
  })
  do.call(rbind, out)
}
