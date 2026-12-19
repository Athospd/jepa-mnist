source("renv/activate.R")

# torch's Windows CUDA build loads cuDNN lazily by name: put its lib folder
# on the PATH so convolutions on the GPU find cudnn_*.dll.
local({
  lib <- file.path(system.file(package = "torch"), "lib")
  if (.Platform$OS.type == "windows" && dir.exists(lib)) {
    Sys.setenv(PATH = paste(normalizePath(lib), Sys.getenv("PATH"), sep = ";"))
  }
})
