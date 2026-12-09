pub mod audio;
pub mod decoder;
pub mod export;
pub mod probe;
pub mod thumbnail;

pub use audio::*;
pub use decoder::*;
pub use export::*;
pub use probe::*;
pub use thumbnail::*;

use std::sync::{Arc, Once};

/// Optional callback invoked by background media threads when new events are ready for the UI.
pub type Waker = Arc<dyn Fn() + Send + Sync>;

static FFMPEG_INIT: Once = Once::new();

pub fn ensure_ffmpeg_init() {
    FFMPEG_INIT.call_once(|| {
        let _ = ffmpeg_next::init();
        unsafe {
            ffmpeg_next::ffi::av_log_set_level(ffmpeg_next::ffi::AV_LOG_ERROR);
        }
    });
}
