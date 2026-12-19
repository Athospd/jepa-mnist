# Evaluating frozen features: a linear probe (multinomial logistic regression)
# and k-nearest neighbours. Features are standardised with the training stats.

standardise <- function(train, test) {
  mu <- colMeans(train)
  s <- apply(train, 2, sd) + 1e-6
  list(train = sweep(sweep(train, 2, mu), 2, s, "/"), test = sweep(sweep(test, 2, mu), 2, s, "/"))
}

as_float <- function(m) torch::torch_tensor(m, dtype = torch::torch_float(), device = torch_device())

# Accuracy of a linear classifier fit on `train` features, scored on `test`.
linear_probe <- function(train, y_train, test, y_test, epochs = 200, lr = 0.05, wd = 1e-4, seed = 1) {
  torch::torch_manual_seed(seed)
  f <- standardise(train, test)
  xt <- as_float(f$train)
  yt <- torch::torch_tensor(as.integer(y_train) + 1L, dtype = torch::torch_long(), device = torch_device())
  fit <- torch::nn_linear(ncol(train), 10)$to(device = torch_device())
  opt <- torch::optim_adam(fit$parameters, lr = lr, weight_decay = wd)
  for (i in seq_len(epochs)) {   # full batch: the features fit in memory
    loss <- torch::nnf_cross_entropy(fit(xt), yt)
    opt$zero_grad(); loss$backward(); opt$step()
  }
  pred <- torch::with_no_grad(fit(as_float(f$test))$argmax(dim = 2))
  mean(torch::as_array(pred$cpu()) - 1L == y_test)
}

# k-NN accuracy (cosine similarity, majority vote of the k nearest).
knn_probe <- function(train, y_train, test, y_test, k = 10) {
  f <- standardise(train, test)
  a <- torch::nnf_normalize(as_float(f$train), dim = 2)
  b <- torch::nnf_normalize(as_float(f$test), dim = 2)
  # in chunks of 1000 test rows: a full test x train similarity matrix is GBs
  chunks <- split(seq_len(nrow(test)), ceiling(seq_len(nrow(test)) / 1000))
  nn <- do.call(rbind, lapply(chunks, function(i) {
    torch::as_array(torch::torch_topk(torch::torch_mm(b[i, ], a$t()), k, dim = 2)[[2]]$cpu())
  }))
  votes <- matrix(y_train[nn], nrow = nrow(nn))
  pred <- apply(votes, 1, function(v) as.integer(names(which.max(table(v)))))
  mean(pred == y_test)
}

# The same `n` training images per digit for every feature set (same seed),
# so the label budgets compare like with like.
label_subset <- function(y, n, seed = 1) {
  set.seed(seed)
  sort(unlist(lapply(split(seq_along(y), y), function(i) if (n >= length(i)) i else sample(i, n))))
}

# Every probe on one feature set: linear and k-NN at each label budget
# (labelled training images per digit; Inf = all 60,000).
evaluate_features <- function(features, mnist, budgets = c(10, 100, 1000, Inf), name = "") {
  stopifnot(nrow(features$train) == length(mnist$train_y), nrow(features$test) == length(mnist$test_y))
  do.call(rbind, lapply(budgets, function(n) {
    i <- label_subset(mnist$train_y, n)
    data.frame(
      features = name,
      labels_per_digit = n,
      n_labels = length(i),
      linear = linear_probe(features$train[i, ], mnist$train_y[i], features$test, mnist$test_y),
      knn = knn_probe(features$train[i, ], mnist$train_y[i], features$test, mnist$test_y, k = min(10, n))
    )
  }))
}

# Per-image outputs of the linear read-out at one label budget: the same fit as
# linear_probe() (same subset, seed and settings), but keeping, for every test
# image, the predicted digit and the 10 probabilities. This is what using the
# model looks like: image -> features -> 10 scores -> softmax -> digit.
# (A copy of linear_probe's fit rather than a refactor, so the published
# probe targets keep their exact code and results.)
probe_predictions <- function(features, mnist, n = 10, name = "", epochs = 200, lr = 0.05, wd = 1e-4, seed = 1) {
  i <- label_subset(mnist$train_y, n)
  torch::torch_manual_seed(seed)
  f <- standardise(features$train[i, ], features$test)
  xt <- as_float(f$train)
  yt <- torch::torch_tensor(as.integer(mnist$train_y[i]) + 1L, dtype = torch::torch_long(), device = torch_device())
  fit <- torch::nn_linear(ncol(f$train), 10)$to(device = torch_device())
  opt <- torch::optim_adam(fit$parameters, lr = lr, weight_decay = wd)
  for (e in seq_len(epochs)) {
    loss <- torch::nnf_cross_entropy(fit(xt), yt)
    opt$zero_grad(); loss$backward(); opt$step()
  }
  p <- torch::with_no_grad(torch::as_array(torch::nnf_softmax(fit(as_float(f$test)), dim = 2)$cpu()))
  colnames(p) <- paste0("p", 0:9)
  data.frame(features = name, labels_per_digit = n, id = seq_len(nrow(p)), truth = mnist$test_y,
             pred = max.col(p, ties.method = "first") - 1L, confidence = apply(p, 1, max), p)
}

# What has to be kept to use the model, and how long using it takes on this
# machine: embed and classify the 10,000 test images with the frozen encoder,
# on the GPU (if there is one) and on the CPU. Times are measurements, so they
# vary a little between machines and runs.
inference_cost <- function(model, mnist, reps = 3) {
  enc <- load_encoder(model$weights, model$config)
  n_encoder <- sum(vapply(enc$parameters, function(p) p$numel(), numeric(1)))
  time_on <- function(device) {
    e <- load_encoder(model$weights, model$config)$to(device = device)
    x <- torch::torch_tensor(mnist$test_x, dtype = torch::torch_float())
    run <- function() torch::with_no_grad({
      for (b in split(seq_len(dim(x)[1]), ceiling(seq_len(dim(x)[1]) / 2000))) e(x[b, , ]$to(device = device))$cpu()
    })
    run()   # warm-up: the first call loads kernels
    min(vapply(seq_len(reps), function(r) system.time(run())[["elapsed"]], numeric(1)))
  }
  data.frame(
    encoder_parameters = n_encoder,
    readout_parameters = model$config$dim * 10 + 10,
    test_images = dim(mnist$test_x)[1],
    seconds_gpu = if (torch::cuda_is_available()) time_on(torch::torch_device("cuda")) else NA_real_,
    seconds_cpu = time_on(torch::torch_device("cpu"))
  )
}
