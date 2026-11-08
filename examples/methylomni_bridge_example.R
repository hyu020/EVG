# Example R workflow: Exporting MethylOmni clock scores and beta matrices for EVG
library(MethylOmni)

# 1. Construct a synthetic CpG-by-sample beta matrix
ids <- c("GlobalClock160", "GlobalClock12")
probes <- unique(unlist(lapply(ids, function(id) {
  w <- load_clock_weights(id)
  w$probe[w$probe != "(Intercept)"]
})))

set.seed(4010)
n_samples <- 40
betaM <- matrix(
  runif(length(probes) * n_samples, 0.1, 0.9),
  nrow = length(probes),
  dimnames = list(probes, paste0("Sample_", seq_len(n_samples)))
)
chronAge <- setNames(runif(n_samples, 20, 70), colnames(betaM))

# 2. Compute clocks in MethylOmni
fit <- compute_clocks(
  betaM,
  clockNames = ids,
  chronAge = chronAge,
  tissue = "whole blood",
  platform = "EPICv2",
  missing_policy = "strict"
)

# 3. Export sample-by-clock scores and sample-by-CpG transposed matrix for EVG
sample_meta <- data.frame(
  sample_id = colnames(betaM),
  exposure = rnorm(n_samples),
  age = unname(chronAge),
  family_id = rep(paste0("FAM_", seq_len(n_samples / 2)), each = 2)
)

evg_bundle <- export_evg_inputs(
  result = fit,
  sample_data = sample_meta,
  betaM = betaM,
  out_dir = tempdir()
)
print(evg_bundle$files)
