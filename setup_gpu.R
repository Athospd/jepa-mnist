# One-off setup: the project library (renv), with torch's CUDA 12.8 build.
#   Rscript setup_gpu.R
# Without an NVIDIA GPU: renv::restore(exclude = "torch"); install.packages("torch")
# and the pipeline runs on the CPU (slower).
renv::restore(exclude = "torch", prompt = FALSE)   # every other package, at the locked versions
options(timeout = 3600)
install.packages("torch", repos = c(torch = "https://torch-cdn.mlverse.org/packages/cu128/0.17.0/",
                                    CRAN = "https://cloud.r-project.org"))

# The Windows CUDA build (0.17.0, cu128) ships copies of ~200 Windows system
# DLLs in torch/lib (kernel32.dll, bcrypt.dll, ...). Windows Code Integrity
# refuses to load them ("An Application Control policy has blocked this
# file"), so torch can't start. Move them aside and let Windows load its own.
if (.Platform$OS.type == "windows") {
  lib <- file.path(find.package("torch"), "lib")
  dlls <- list.files(lib, "[.]dll$", ignore.case = TRUE)
  sys <- tolower(list.files(file.path(Sys.getenv("SystemRoot"), "System32"), "[.]dll$", ignore.case = TRUE))
  keep <- c("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")  # redistributables torch was built with
  move <- dlls[tolower(dlls) %in% sys & !tolower(dlls) %in% keep]
  aside <- file.path(dirname(lib), "lib-system-dlls")
  dir.create(aside, showWarnings = FALSE)
  file.rename(file.path(lib, move), file.path(aside, move))
  message("Moved ", length(move), " bundled Windows system DLLs to ", aside)
}

library(torch)
stopifnot(cuda_is_available())
x <- torch_randn(1000, 1000, device = "cuda")
print(x$matmul(x)$sum()$item())
