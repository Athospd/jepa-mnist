# The numbers the video shows, in one JSON file (read and asserted by the
# video's stats.py). Returns the path, for a file target.
write_results <- function(history, probes, spectrum, path) {
  dir.create(dirname(path), showWarnings = FALSE, recursive = TRUE)
  ranks <- unique(spectrum[c("features", "effective_rank")])
  top <- spectrum[spectrum$component == 1, c("features", "share")]
  out <- list(
    history = history,
    probes = transform(probes, labels_per_digit = ifelse(is.finite(labels_per_digit), labels_per_digit, -1)),
    effective_rank = setNames(as.list(ranks$effective_rank), ranks$features),
    top_direction_share = setNames(as.list(top$share), top$features),
    software = list(R = R.version.string, torch = as.character(utils::packageVersion("torch")),
                    targets = as.character(utils::packageVersion("targets")),
                    device = unique(history$device))
  )
  jsonlite::write_json(out, path, auto_unbox = TRUE, digits = 6, pretty = TRUE)
  path
}
