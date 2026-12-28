use sysinfo::System;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryProfile {
    /// Plenty of free RAM (>= 12 GiB). Full working resolutions and multi-band depth bokeh.
    High,
    /// Moderate free RAM (6..12 GiB). Disables ORT arena hoarding and caps thread count.
    Balanced,
    /// Tight free RAM (< 6 GiB). Strict no-arena mode, leaner working dimensions,
    /// and single-band bokeh fallback on very high-megapixel photos.
    Constrained,
}

impl MemoryProfile {
    pub fn label(&self) -> &'static str {
        match self {
            MemoryProfile::High => "high",
            MemoryProfile::Balanced => "balanced",
            MemoryProfile::Constrained => "constrained",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResourceBudget {
    pub total_ram_mb: u64,
    pub available_ram_mb: u64,
    pub logical_cpus: usize,
    pub profile: MemoryProfile,
    /// Thread pool size passed to ONNX Runtime sessions.
    pub ort_threads: usize,
    /// Whether ORT may keep a persistent CPU memory arena across inferences.
    pub use_ort_arena: bool,
    /// Whether ORT may pre-cache static activation buffers per input shape.
    pub use_memory_pattern: bool,
    /// Working long-edge limit for matting inference.
    pub matting_max_dim: u32,
    /// Working long-edge limit for depth inference.
    pub depth_max_dim: u32,
    /// Working long-edge limit for scene parsing inference.
    pub scene_parse_max_dim: u32,
}

impl ResourceBudget {
    /// Probes live OS memory and CPU availability across Linux, macOS, Windows, and FreeBSD.
    pub fn detect() -> Self {
        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .max(1);
        let Ok(mut sys) = System::new() else {
            // Safe conservative fallback if the OS denies memory queries.
            return Self::from_metrics(8192, 4096, logical_cpus);
        };
        sys.refresh_memory();
        let total_ram_mb = sys.total_memory() / (1024 * 1024);
        // On some platforms `available_memory()` can return 0; fall back to `free_memory()`.
        let avail_bytes = sys.available_memory();
        let available_ram_mb = if avail_bytes > 0 {
            avail_bytes / (1024 * 1024)
        } else {
            sys.free_memory() / (1024 * 1024)
        };

        Self::from_metrics(total_ram_mb, available_ram_mb, logical_cpus)
    }

    /// Computes a deterministic resource budget from raw memory (MiB) and CPU counts.
    pub fn from_metrics(total_ram_mb: u64, available_ram_mb: u64, logical_cpus: usize) -> Self {
        let cpus = logical_cpus.max(1);
        let profile = if available_ram_mb >= 12 * 1024 {
            MemoryProfile::High
        } else if available_ram_mb >= 6 * 1024 {
            MemoryProfile::Balanced
        } else {
            MemoryProfile::Constrained
        };

        let (ort_threads, use_ort_arena, use_memory_pattern, matting_max_dim, depth_max_dim, scene_parse_max_dim) =
            match profile {
                MemoryProfile::High => (
                    (cpus * 3 / 4).clamp(2, 12),
                    // Keep arena off even on High so switching between heavy models never strands GBs.
                    false,
                    false,
                    1024,
                    768,
                    640,
                ),
                MemoryProfile::Balanced => (
                    (cpus / 2).clamp(2, 8),
                    false,
                    false,
                    1024,
                    640,
                    640,
                ),
                MemoryProfile::Constrained => (
                    (cpus / 2).clamp(1, 4),
                    false,
                    false,
                    768,
                    518,
                    512,
                ),
            };

        Self {
            total_ram_mb,
            available_ram_mb,
            logical_cpus: cpus,
            profile,
            ort_threads,
            use_ort_arena,
            use_memory_pattern,
            matting_max_dim,
            depth_max_dim,
            scene_parse_max_dim,
        }
    }

    /// Decides whether 3-band depth bokeh fits comfortably in current available RAM for `(w, h)`.
    /// Even streamed band-by-band, `photocraft-cli` still opens one full-res image at a time.
    pub fn allow_depth_bands(&self, width: u32, height: u32) -> bool {
        let mp = (width as f64 * height as f64) / 1_000_000.0;
        match self.profile {
            MemoryProfile::High => true,
            MemoryProfile::Balanced => mp <= 45.0,
            MemoryProfile::Constrained => mp <= 16.0,
        }
    }

    /// Warns when an extremely large photo may pressure tight RAM.
    pub fn image_warning(&self, width: u32, height: u32) -> Option<String> {
        let mp = (width as f64 * height as f64) / 1_000_000.0;
        // Rough peak for linear f32 base + single band accumulator + external CLI subprocess.
        let est_mb = (mp * 52.0) as u64 + 600;
        if est_mb > self.available_ram_mb && self.available_ram_mb > 0 {
            Some(format!(
                "Image is {:.1} MP (estimated peak ~{} MiB vs {} MiB free RAM); using low-memory mode",
                mp, est_mb, self.available_ram_mb
            ))
        } else {
            None
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "profile={}  ram={}/{} MiB free  cpus={}  ort_threads={}  arena={}",
            self.profile.label(),
            self.available_ram_mb,
            self.total_ram_mb,
            self.logical_cpus,
            self.ort_threads,
            if self.use_ort_arena { "on" } else { "off" }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_expected_profiles_from_available_ram() {
        let high = ResourceBudget::from_metrics(32768, 20480, 16);
        assert_eq!(high.profile, MemoryProfile::High);
        assert!(!high.use_ort_arena);
        assert!(high.allow_depth_bands(7008, 4672));

        let bal = ResourceBudget::from_metrics(19456, 9500, 16);
        assert_eq!(bal.profile, MemoryProfile::Balanced);
        assert!(bal.ort_threads <= 8);
        assert!(bal.allow_depth_bands(7008, 4672));

        let low = ResourceBudget::from_metrics(8192, 3200, 8);
        assert_eq!(low.profile, MemoryProfile::Constrained);
        assert_eq!(low.matting_max_dim, 768);
        assert!(!low.allow_depth_bands(7008, 4672));
        assert!(low.allow_depth_bands(1864, 4096));
    }

    #[test]
    fn live_detect_reports_nonzero_cpu_and_memory() {
        let b = ResourceBudget::detect();
        assert!(b.logical_cpus >= 1);
        assert!(b.total_ram_mb > 0);
        assert!(b.ort_threads >= 1);
    }
}
