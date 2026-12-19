# Figures for the reports (and the video). One colour per feature set,
# everywhere: the channel's palette.
SET_COLOURS <- c(lejepa = "#2bb673", no_sigreg = "#e0457b", random = "#d99a1e", pixels = "#3a8fd1")
SET_LABELS <- c(lejepa = "LeJEPA (with SIGReg)", no_sigreg = "JEPA without SIGReg",
                random = "random encoder", pixels = "raw pixels")

image_df <- function(x, ids) {
  do.call(rbind, lapply(seq_along(ids), function(k) {
    data.frame(panel = k, row = rep(1:28, 28), col = rep(1:28, each = 28), value = as.vector(x[ids[k], , ]))
  }))
}

theme_digits <- function() {
  ggplot2::theme_void() + ggplot2::theme(legend.position = "none", strip.text = ggplot2::element_text(size = 9))
}

# The first 40 training digits with their labels.
plot_digits <- function(mnist, n = 40) {
  digit_grid(image_df(mnist$train_x, seq_len(n)), setNames(paste("label", mnist$train_y[seq_len(n)]), seq_len(n)))
}

# (a separate function, so the plot's environment doesn't hold all of MNIST)
digit_grid <- function(d, labels) {
  ggplot2::ggplot(d, ggplot2::aes(col, -row, fill = value)) +
    ggplot2::geom_raster() +
    ggplot2::scale_fill_gradient(low = "white", high = "black") +
    ggplot2::facet_wrap(~ panel, nrow = 4, labeller = ggplot2::as_labeller(labels)) +
    ggplot2::coord_equal() + theme_digits()
}

# What the model sees in training: per digit, its 2 global views (shifted)
# and 4 local views (shifted, with blocks of 4 x 4 patches hidden).
make_views <- function(mnist, ids = c(1, 2, 3), locals = 4, seed = 7) {
  set.seed(seed); torch::torch_manual_seed(seed)
  x <- torch::torch_tensor(mnist$train_x[ids, , , drop = FALSE], dtype = torch::torch_float())
  views <- c(
    lapply(1:2, function(i) torch::as_array(shift_images(x))),
    lapply(seq_len(locals), function(i) torch::as_array(shift_images(x) * block_mask(length(ids))))
  )
  do.call(rbind, lapply(seq_along(views), function(v) {
    d <- image_df(views[[v]], seq_along(ids))
    d$view <- if (v <= 2) paste("global", v) else paste("local", v - 2)
    d$digit <- paste("image", ids[d$panel])
    d
  }))
}

plot_views <- function(views) {
  ggplot2::ggplot(views, ggplot2::aes(col, -row, fill = value)) +
    ggplot2::geom_raster() +
    ggplot2::scale_fill_gradient(low = "white", high = "black") +
    ggplot2::facet_grid(digit ~ factor(view, unique(view))) +
    ggplot2::coord_equal() + theme_digits()
}

# The training history of each model, one row per model and epoch.
bind_history <- function(...) {
  models <- list(...)
  do.call(rbind, lapply(names(models), function(nm) cbind(variant = nm, device = models[[nm]]$device, models[[nm]]$history)))
}

plot_training <- function(history) {
  long <- rbind(
    data.frame(history[c("variant", "epoch")], what = "prediction loss (views -> centre)", value = history$predict),
    data.frame(history[c("variant", "epoch")], what = "SIGReg (distance from a Gaussian)", value = history$sigreg),
    data.frame(history[c("variant", "epoch")], what = "spread of the embeddings", value = history$spread)
  )
  long$what <- factor(long$what, unique(long$what))
  ggplot2::ggplot(long, ggplot2::aes(epoch, value, colour = variant)) +
    ggplot2::geom_line(linewidth = 1) +
    ggplot2::facet_wrap(~ what, scales = "free_y", nrow = 1) +
    ggplot2::scale_colour_manual(values = SET_COLOURS, labels = SET_LABELS) +
    ggplot2::scale_y_log10() +
    ggplot2::labs(x = "epoch", y = NULL, colour = NULL) +
    ggplot2::theme_minimal() + ggplot2::theme(legend.position = "bottom")
}

# The singular values of the (centred) test embeddings, as shares of the
# variance. A collapsed representation puts almost everything in a few
# directions. Effective rank = exp(entropy of the shares).
embedding_spectrum <- function(...) {
  sets <- list(...)
  do.call(rbind, lapply(names(sets), function(nm) {
    s <- svd(scale(sets[[nm]]$test, scale = FALSE), nu = 0, nv = 0)$d^2
    p <- s / sum(s)
    data.frame(features = nm, component = seq_along(p), share = p,
               effective_rank = exp(-sum(p[p > 0] * log(p[p > 0]))))
  }))
}

plot_spectrum <- function(spectrum) {
  ggplot2::ggplot(spectrum, ggplot2::aes(component, share, colour = features)) +
    ggplot2::geom_line(linewidth = 1) +
    ggplot2::scale_y_log10() +
    ggplot2::scale_colour_manual(values = SET_COLOURS, labels = SET_LABELS) +
    ggplot2::labs(x = "direction (sorted)", y = "share of the variance (log scale)", colour = NULL) +
    ggplot2::theme_minimal() + ggplot2::theme(legend.position = "bottom")
}

# The test embeddings on their first two principal components, by digit.
pca_points <- function(..., labels) {
  sets <- list(...)
  do.call(rbind, lapply(names(sets), function(nm) {
    pc <- stats::prcomp(sets[[nm]]$test, rank. = 2)$x
    data.frame(features = nm, pc1 = pc[, 1], pc2 = pc[, 2], digit = factor(labels))
  }))
}

plot_pca <- function(points) {
  ggplot2::ggplot(points, ggplot2::aes(pc1, pc2, colour = digit)) +
    ggplot2::geom_point(size = 0.3, alpha = 0.5) +
    ggplot2::facet_wrap(~ features, scales = "free", labeller = ggplot2::as_labeller(SET_LABELS)) +
    ggplot2::guides(colour = ggplot2::guide_legend(override.aes = list(size = 3, alpha = 1))) +
    ggplot2::labs(x = "PC 1", y = "PC 2") +
    ggplot2::theme_minimal()
}

plot_label_efficiency <- function(probes) {
  probes$labels <- ifelse(is.finite(probes$labels_per_digit), probes$labels_per_digit, 6000)
  long <- rbind(
    data.frame(probes[c("features", "labels")], probe = "linear probe", accuracy = probes$linear),
    data.frame(probes[c("features", "labels")], probe = "k-nearest neighbours", accuracy = probes$knn)
  )
  ggplot2::ggplot(long, ggplot2::aes(labels, accuracy, colour = features)) +
    ggplot2::geom_line(linewidth = 1) + ggplot2::geom_point() +
    ggplot2::facet_wrap(~ probe) +
    ggplot2::scale_x_log10(breaks = c(10, 100, 1000, 6000), labels = c("10", "100", "1,000", "all")) +
    ggplot2::scale_y_continuous(labels = function(v) paste0(round(100 * v), "%")) +
    ggplot2::scale_colour_manual(values = SET_COLOURS, labels = SET_LABELS) +
    ggplot2::labs(x = "labelled training images per digit", y = "test accuracy", colour = NULL) +
    ggplot2::theme_minimal() + ggplot2::theme(legend.position = "bottom")
}

# For a few test digits, their nearest training images in LeJEPA's
# embedding (cosine): what "close in representation" means.
nearest_neighbours <- function(features, mnist, queries = c(1, 2, 3, 4, 5, 8), k = 6) {
  f <- standardise(features$train, features$test)
  a <- f$train / sqrt(rowSums(f$train^2))
  b <- f$test[queries, , drop = FALSE] / sqrt(rowSums(f$test[queries, , drop = FALSE]^2))
  sim <- b %*% t(a)
  do.call(rbind, lapply(seq_along(queries), function(q) {
    nn <- order(-sim[q, ])[seq_len(k)]
    rbind(
      cbind(image_df(mnist$test_x, queries[q]), query = q, rank = 0, label = mnist$test_y[queries[q]]),
      do.call(rbind, lapply(seq_len(k), function(r) {
        cbind(image_df(mnist$train_x, nn[r]), query = q, rank = r, label = mnist$train_y[nn[r]])
      }))
    )
  }))
}

plot_neighbours <- function(nn) {
  ggplot2::ggplot(nn, ggplot2::aes(col, -row, fill = value)) +
    ggplot2::geom_raster() +
    ggplot2::scale_fill_gradient(low = "white", high = "black") +
    ggplot2::facet_grid(query ~ rank, labeller = ggplot2::labeller(
      rank = function(r) ifelse(r == "0", "test digit", paste("neighbour", r)), query = function(q) rep("", length(q)))) +
    ggplot2::coord_equal() + theme_digits()
}

# LeJEPA against the standard way, by label budget: the same CNN trained on
# the labels only, LeJEPA fine-tuned on them (each the mean of 3 seeds, with
# their range), and the frozen-encoder read-outs (LeJEPA, raw pixels).
plot_standard_way <- function(classifiers, probes) {
  x_of <- function(n) ifelse(is.finite(n), n, 6000)
  runs <- aggregate(accuracy ~ method + labels_per_digit, classifiers,
                    function(a) c(mean = mean(a), lo = min(a), hi = max(a)))
  runs <- data.frame(method = runs$method, labels = x_of(runs$labels_per_digit), runs$accuracy)
  ro <- probes[probes$features %in% c("lejepa", "pixels"), ]
  ro <- data.frame(method = paste0("readout_", ro$features), labels = x_of(ro$labels_per_digit),
                   mean = ro$linear, lo = ro$linear, hi = ro$linear)
  d <- rbind(runs, ro)
  cols <- c(supervised = "#d99a1e", finetune = "#9b7be0", readout_lejepa = "#2bb673", readout_pixels = "#3a8fd1")
  labs <- c(supervised = "standard: same CNN, trained on the labels only", finetune = "LeJEPA, fine-tuned on the labels",
            readout_lejepa = "LeJEPA, frozen + linear read-out", readout_pixels = "raw pixels + linear read-out")
  ggplot2::ggplot(d, ggplot2::aes(labels, mean, colour = method, fill = method)) +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = lo, ymax = hi), alpha = 0.2, colour = NA) +
    ggplot2::geom_line(linewidth = 1) + ggplot2::geom_point() +
    ggplot2::scale_x_log10(breaks = c(10, 100, 1000, 6000), labels = c("10", "100", "1,000", "all")) +
    ggplot2::scale_y_continuous(labels = function(v) paste0(round(100 * v), "%")) +
    ggplot2::scale_colour_manual(values = cols, labels = labs) + ggplot2::scale_fill_manual(values = cols, labels = labs) +
    ggplot2::labs(x = "labelled training images per digit", y = "test accuracy", colour = NULL, fill = NULL) +
    ggplot2::guides(colour = ggplot2::guide_legend(ncol = 2)) +
    ggplot2::theme_minimal() + ggplot2::theme(legend.position = "bottom")
}
