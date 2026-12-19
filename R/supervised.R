# The standard way to model the digits, for comparison: the same CNN plus a
# linear head, trained end-to-end with cross-entropy on the labelled images
# only. `model = NULL` starts from random weights (vanilla supervised);
# `model = model_lejepa` starts from the LeJEPA encoder (fine-tuning).
#
# One recipe for every run: the same +-2 pixel shifts the JEPA views use,
# AdamW with a one-cycle schedule, a fixed number of steps whatever the label
# budget, and no early stopping (the test set is only read once, at the end).
# The only difference when fine-tuning: the pretrained encoder learns 10x
# slower than the new head, so the labels adjust it rather than overwrite it.
train_classifier <- function(mnist, n, model = NULL, steps = 1500, batch = 256, lr = 1e-3, seed = 1) {
  i <- label_subset(mnist$train_y, n)   # the same labelled images as the probes
  set.seed(seed)
  torch::torch_manual_seed(seed)
  device <- torch_device()
  t0 <- Sys.time()
  enc <- load_encoder(model$weights, model$config %||% list(dim = 128), seed = seed)$train()
  head <- torch::nn_linear(128, 10)$to(device = device)
  enc_lr <- if (is.null(model)) lr else lr / 10
  opt <- torch::optim_adamw(list(list(params = enc$parameters, lr = enc_lr), list(params = head$parameters, lr = lr)),
                            lr = lr, weight_decay = 0.05)
  sched <- torch::lr_one_cycle(opt, max_lr = c(enc_lr, lr), total_steps = steps, cycle_momentum = FALSE)
  x <- torch::torch_tensor(mnist$train_x[i, , , drop = FALSE], dtype = torch::torch_float(), device = device)
  y <- torch::torch_tensor(as.integer(mnist$train_y[i]) + 1L, dtype = torch::torch_long(), device = device)
  m <- length(i)
  for (s in seq_len(steps)) {
    b <- if (m <= batch) seq_len(m) else sample.int(m, batch)
    loss <- torch::nnf_cross_entropy(head(enc(shift_images(x[b, , ]))), y[b])
    opt$zero_grad(); loss$backward(); opt$step(); sched$step()
  }
  enc$eval(); head$eval()
  test <- mnist$test_x
  pred <- unlist(lapply(split(seq_len(dim(test)[1]), ceiling(seq_len(dim(test)[1]) / 2000)), function(b) {
    xb <- torch::torch_tensor(test[b, , , drop = FALSE], dtype = torch::torch_float(), device = device)
    torch::with_no_grad(torch::as_array(head(enc(xb))$argmax(dim = 2)$cpu())) - 1L
  }))
  data.frame(method = if (is.null(model)) "supervised" else "finetune", labels_per_digit = n, n_labels = m,
             seed = seed, accuracy = mean(pred == mnist$test_y),
             seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")))
}
