//! Proxicord 2.0 command-line entry point.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    proxicord::cli::run(args);
}
