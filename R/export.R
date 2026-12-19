# The numbers the video shows, in one JSON file (read and asserted by the
# video's stats.py). Returns the path, for a file target.
write_results <- function(history, probes, spectrum, predictions, inference, classifiers, path) {
  dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
  ranks <- unique(spectrum[c("features", "effective_rank")])
  top <- spectrum[spectrum$component == 1, c("features", "share")]
  out <- list(
    history = history,
    probes = finite_budgets(probes),
    effective_rank = setNames(as.list(ranks$effective_rank), ranks$features),
    top_direction_share = setNames(as.list(top$share), top$features),
    in_practice = practice_summary(predictions),
    inference = as.list(inference),
    classifiers = finite_budgets(classifiers),
    software = list(R = R.version.string, torch = as.character(utils::packageVersion("torch")),
                    targets = as.character(utils::packageVersion("targets")),
                    device = unique(history$device))
  )
  jsonlite::write_json(out, path, auto_unbox = TRUE, digits = 6, pretty = TRUE)
  path
}

finite_budgets <- function(d) transform(d, labels_per_digit = ifelse(is.finite(labels_per_digit), labels_per_digit, -1))

# Using the read-outs fit on 10 labels per digit, over the 10,000 test images:
# mistakes, where LeJEPA and the raw pixels disagree, accuracy per digit, how
# sure each read-out is when right and when wrong, what is left wrong after
# keeping only its most confident 70%, and what the collapsed model predicts.
practice_summary <- function(predictions, keep = 0.7) {
  w <- split(predictions, predictions$features)
  L <- w$lejepa; P <- w$pixels
  right <- function(d) d$pred == d$truth
  per_set <- lapply(w, function(d) {
    top <- order(-d$confidence)[seq_len(round(keep * nrow(d)))]
    list(errors = sum(!right(d)),
         accuracy_by_digit = as.list(setNames(tapply(right(d), d$truth, mean), 0:9)),
         confidence_right = mean(d$confidence[right(d)]),
         confidence_wrong = mean(d$confidence[!right(d)]),
         confidence_mean = mean(d$confidence),
         kept_errors = sum(!right(d)[top]),
         kept = length(top),
         predicted = as.list(setNames(tabulate(d$pred + 1L, 10), 0:9)))
  })
  list(labels_per_digit = unique(predictions$labels_per_digit), test_images = nrow(L), keep_share = keep,
       truth = as.list(setNames(tabulate(L$truth + 1L, 10), 0:9)),
       sets = per_set,
       lejepa_only_right = sum(right(L) & !right(P)),
       pixels_only_right = sum(right(P) & !right(L)),
       both_wrong = sum(!right(L) & !right(P)))
}
