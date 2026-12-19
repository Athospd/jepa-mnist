# LeJEPA on MNIST, with torch for R: does a model that never sees a label
# learn what a digit is? Run with targets::tar_make(); watch it with
# targetsboard::tar_board().
library(targets)
library(tarchetypes)

tar_source()
tar_option_set(packages = "ggplot2", format = "qs", seed = 1)

EPOCHS <- 30  # training epochs for each model
dir.create("data", showWarnings = FALSE)  # where the MNIST files are downloaded

# Two models, the same in every way but one: with and without SIGReg.
models <- tar_map(
  values = list(variant = c("lejepa", "no_sigreg"), lambda = c(0.05, 0)),
  names = variant,
  tar_target(model, train_lejepa(mnist$train_x, lambda = lambda, epochs = EPOCHS, seed = 1)),
  tar_target(features, encoder_features(mnist, model))
)

# The model in use: per-image outputs of the read-out fit on 10 labels per digit.
predictions_map <- tar_map(
  values = list(set = c("lejepa", "no_sigreg", "random", "pixels"),
                feats = rlang::syms(c("features_lejepa", "features_no_sigreg", "features_random", "features_pixels"))),
  names = set,
  tar_target(prediction, probe_predictions(feats, mnist, n = 10, name = set))
)

# The standard way, for comparison: the same CNN trained end-to-end on the
# labels only (from random weights), and LeJEPA fine-tuned on the same labels;
# each at every label budget, with 3 seeds.
classifiers <- tar_map(
  values = tibble::tibble(
    expand.grid(start = c("scratch", "lejepa"), budget = c(10, 100, 1000, Inf), seed = 1:3, stringsAsFactors = FALSE)
  ) |> dplyr::mutate(init = rlang::syms(ifelse(start == "scratch", "no_pretraining", "model_lejepa"))),
  names = c(start, budget, seed),
  tar_target(classifier, train_classifier(mnist, budget, model = init, seed = seed))
)

# Every feature set is scored the same way: linear and k-NN probes, trained
# on 10, 100, 1,000 or all labels per digit.
probes <- tar_map(
  values = list(set = c("lejepa", "no_sigreg", "random", "pixels"),
                feats = rlang::syms(c("features_lejepa", "features_no_sigreg", "features_random", "features_pixels"))),
  names = set,
  tar_target(probe, evaluate_features(feats, mnist, name = set))
)

list(
  # 1. Data
  # mode "wb": binary files (on Windows, "w" would corrupt the gzip files)
  tar_download(mnist_files, urls = mnist_urls(), paths = file.path("data", MNIST_FILES), mode = "wb"),
  tar_target(mnist, read_mnist(mnist_files)),
  tar_target(digits_plot, plot_digits(mnist)),
  tar_target(views, make_views(mnist)),
  tar_target(views_plot, plot_views(views)),
  tar_quarto(report_data, "reports/1-data.qmd"),

  # 2. Training
  models,
  tar_target(history, bind_history(lejepa = model_lejepa, no_sigreg = model_no_sigreg)),
  tar_target(training_plot, plot_training(history)),
  tar_quarto(report_training, "reports/2-training.qmd"),

  # 3. Evaluation
  tar_target(features_random, encoder_features(mnist)),
  tar_target(features_pixels, pixel_features(mnist)),
  probes,
  tar_combine(probe_results, probes, command = rbind(!!!.x)),
  # in practice: per-image predictions with 10 labels per digit, and the cost of using the encoder
  predictions_map,
  tar_combine(predictions, predictions_map, command = rbind(!!!.x)),
  tar_target(inference, inference_cost(model_lejepa, mnist)),
  tar_target(no_pretraining, NULL),   # the "model" a from-scratch classifier starts from
  classifiers,
  tar_combine(classifier_results, classifiers, command = rbind(!!!.x)),
  tar_target(standard_plot, plot_standard_way(classifier_results, probe_results)),
  tar_quarto(report_practice, "reports/4-in-practice.qmd"),
  tar_target(label_plot, plot_label_efficiency(probe_results)),
  tar_target(spectrum, embedding_spectrum(lejepa = features_lejepa, no_sigreg = features_no_sigreg,
                                          random = features_random)),
  tar_target(spectrum_plot, plot_spectrum(spectrum)),
  tar_target(pca, pca_points(lejepa = features_lejepa, no_sigreg = features_no_sigreg,
                             random = features_random, pixels = features_pixels, labels = mnist$test_y)),
  tar_target(pca_plot, plot_pca(pca)),
  tar_target(neighbours, nearest_neighbours(features_lejepa, mnist)),
  tar_target(neighbours_plot, plot_neighbours(neighbours)),
  tar_quarto(report_evaluation, "reports/3-evaluation.qmd"),

  # 4. Every number the video shows
  tar_file(results_json, write_results(history, probe_results, spectrum, predictions, inference, classifier_results,
                                         "results/results.json"))
)
