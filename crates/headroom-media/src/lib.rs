pub mod audio;
pub mod decoder;
pub mod export;
pub mod probe;

pub use audio::*;
pub use decoder::*;
pub use export::*;
pub use probe::*;

use std::sync::Once;

static FFMPEG_INIT: Once = Once::new();

pub fn ensure_ffmpeg_init() {
    FFMPEG_INIT.call_once(|| {
        let _ = ffmpeg_next::init();
        unsafe {
            ffmpeg_next::ffi::av_log_set_level(ffmpeg_next::ffi::AV_LOG_ERROR);
        }
    });
}
