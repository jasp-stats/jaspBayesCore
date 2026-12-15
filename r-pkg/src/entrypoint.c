// Forward routine registration from C to Rust so the linker retains the static library.

void R_init_jaspBayesCore_extendr(void *dll);
void register_extendr_panic_hook(void);

void R_init_jaspBayesCore(void *dll) {
    register_extendr_panic_hook();
    R_init_jaspBayesCore_extendr(dll);
}
