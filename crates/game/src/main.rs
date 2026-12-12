use bevy::app::AppExit;
use game::config::{ASSETS_ROOT, GameSetup};
use game::{AppMode, ProcessStart, build_app, parse_cli};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    let start = Instant::now();
    let cli = match parse_cli(std::env::args().skip(1)) {
        Ok(cli) => cli,
        Err(e) => {
            eprintln!("collapse: {e}");
            return ExitCode::from(2);
        }
    };
    let mut setup = match GameSetup::load(AppMode::Windowed, Path::new(ASSETS_ROOT), &cli) {
        Ok(setup) => setup,
        Err(e) => {
            eprintln!("collapse: {e}");
            return ExitCode::from(2);
        }
    };
    match game::progression::save::default_save_path() {
        Ok(path) => setup.save_path = Some(path),
        Err(e) => eprintln!("collapse: no save directory ({e}); progress will not be saved"),
    }
    let mut app = build_app(setup);
    app.insert_resource(ProcessStart(start));
    match app.run() {
        AppExit::Success => ExitCode::SUCCESS,
        AppExit::Error(code) => ExitCode::from(code.get()),
    }
}
