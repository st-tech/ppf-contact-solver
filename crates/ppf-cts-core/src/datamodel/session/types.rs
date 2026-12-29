// File: crates/ppf-cts-core/src/datamodel/session/types.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// `Platform`: Windows/Unix discriminator used by the launcher script and
// `command.{sh,bat}` selection.

use ppf_cts_formats::files;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    Windows,
    Unix,
}

impl Platform {

    /// Filename to use when persisting the script. `command.bat` on
    /// Windows; `command.sh` everywhere else.
    pub fn script_filename(self) -> &'static str {
        match self {
            Platform::Windows => files::COMMAND_BAT,
            Platform::Unix => files::COMMAND_SH,
        }
    }
}
