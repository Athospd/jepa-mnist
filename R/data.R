# MNIST, read straight from the IDX files (no torchvision needed).

# Images: a uint8 array n x 28 x 28, scaled to [0, 1].
read_idx_images <- function(path) {
  con <- gzfile(path, "rb")
  on.exit(close(con))
  head <- readBin(con, "integer", n = 4, size = 4, endian = "big")
  stopifnot(head[1] == 2051L, head[3] == 28L, head[4] == 28L)
  n <- head[2]
  px <- readBin(con, "integer", n = n * 784, size = 1, signed = FALSE)
  stopifnot(length(px) == n * 784)
  # IDX is row-major (pixel = 28 * row + col), R arrays are column-major:
  # aperm so that x[i, r, c] is row r, column c of image i.
  aperm(array(t(matrix(px, 784, n)) / 255, c(n, 28, 28)), c(1, 3, 2))
}

read_idx_labels <- function(path) {
  con <- gzfile(path, "rb")
  on.exit(close(con))
  head <- readBin(con, "integer", n = 2, size = 4, endian = "big")
  stopifnot(head[1] == 2049L)
  y <- readBin(con, "integer", n = head[2], size = 1, signed = FALSE)
  stopifnot(length(y) == head[2])
  y
}

# The four MNIST files from the mirror torchvision uses. The checksums are
# the ones torchvision checks: a changed file stops the pipeline.
MNIST_FILES <- c(
  train_x = "train-images-idx3-ubyte.gz", train_y = "train-labels-idx1-ubyte.gz",
  test_x = "t10k-images-idx3-ubyte.gz", test_y = "t10k-labels-idx1-ubyte.gz"
)
MNIST_MD5 <- c(
  train_x = "f68b3c2dcbeaaa9fbdd348bbdeb94873", train_y = "d53e105ee54ea40749a09fcbcd1e9432",
  test_x = "9fb629c4189551a2d022fa330f9573f3", test_y = "ec29112dd5afa0611ce80d1b7f02629c"
)
mnist_urls <- function() paste0("https://ossci-datasets.s3.amazonaws.com/mnist/", MNIST_FILES)

# The downloaded files -> list(train_x, train_y, test_x, test_y).
read_mnist <- function(paths) {
  names(paths) <- names(MNIST_FILES)[match(basename(paths), MNIST_FILES)]
  md5 <- tools::md5sum(paths)
  bad <- names(paths)[md5 != MNIST_MD5[names(paths)]]
  if (length(bad)) stop("MNIST file(s) with an unexpected checksum: ", paste(paths[bad], collapse = ", "))
  out <- list(
    train_x = read_idx_images(paths[["train_x"]]), train_y = read_idx_labels(paths[["train_y"]]),
    test_x = read_idx_images(paths[["test_x"]]), test_y = read_idx_labels(paths[["test_y"]])
  )
  stopifnot(dim(out$train_x) == c(60000, 28, 28), length(out$train_y) == 60000,
            dim(out$test_x) == c(10000, 28, 28), length(out$test_y) == 10000)
  out
}

# Plain pixels as features: the baseline any representation must beat.
pixel_features <- function(mnist) {
  list(train = matrix(mnist$train_x, nrow = 60000), test = matrix(mnist$test_x, nrow = 10000))
}

# An encoder's embeddings of every image (weights = NULL: a random encoder).
encoder_features <- function(mnist, model = NULL) {
  enc <- load_encoder(model$weights, model$config %||% list(dim = 128))
  list(train = embed_images(enc, mnist$train_x), test = embed_images(enc, mnist$test_x))
}
