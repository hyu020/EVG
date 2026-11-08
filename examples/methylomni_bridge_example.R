# Export native scores and complete linear inputs from MethylOmni 0.4.1.
library(MethylOmni)
ids <- c("GlobalClock160", "GlobalClock12")
probes <- unique(unlist(lapply(ids, function(id) {
  w <- load_clock_weights(id)
  w$probe[w$probe != "(Intercept)"]
})))
set.seed(4010)
n <- 40
betaM <- matrix(runif(length(probes) * n, .1, .9), length(probes),
                dimnames=list(probes, paste0("Sample_", seq_len(n))))
exposure <- setNames(rnorm(n), colnames(betaM))
families <- setNames(rep(paste0("F", seq_len(n/2)), each=2), colnames(betaM))
args <- commandArgs(trailingOnly=TRUE)
destination <- if (length(args)) args[1] else "evg_inputs"
bundle <- export_evg_inputs(betaM, clockNames=ids, exposure=rev(exposure),
                            clusters=rev(families), out_dir=destination,
                            mode="both", tissue="whole blood", platform="EPICv2")
stopifnot(identical(unname(bundle$exposure), unname(exposure)))
print(dim(bundle$scores))
# Python: from evg import read_methylomni_bundle
#         bundle = read_methylomni_bundle("evg_inputs")
