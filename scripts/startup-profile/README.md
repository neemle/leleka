Holder-job templates used for the startup profile (`spec node deploy.md`, section 6b/10). Substitute `@V@` (`base` or `opt`: the prefix
`~/work/deploy-run/$V`), `@COLD@` (`yes` evicts the shards from the page cache first), `@STARTS@` (supervised starts in the job) and
`@STAMPS@` (`yes` adds the stamp runs) with `sed`, name the result `9gN-start-*.sh` and drop it into the holder's `jobs/` directory.
`laptop-verify.sh BIN LABEL [cold] [engine args]` is the CPU-only (`--verify-only`) measurement used on the WSL2 laptop.
