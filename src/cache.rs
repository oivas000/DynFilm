use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct DiskCache {
    root: PathBuf,
}

impl DiskCache {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn entry_path(&self, source_hash: &str, kind: &str, model_id: &str) -> PathBuf {
        let safe_model = model_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' })
            .collect::<String>();
        let bucket = &source_hash[..source_hash.len().min(2)];
        self.root
            .join(kind)
            .join(bucket)
            .join(format!("{source_hash}_{safe_model}.bin"))
    }

    /// Reads a cached grayscale f32 map stored as `[u32 w][u32 h][f32...]` (little-endian).
    pub fn load_map(
        &self,
        source_hash: &str,
        kind: &str,
        model_id: &str,
    ) -> Option<(u32, u32, Vec<f32>)> {
        let path = self.entry_path(source_hash, kind, model_id);
        let bytes = fs::read(path).ok()?;
        if bytes.len() < 8 {
            return None;
        }
        let w = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
        let h = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        let expected_len = 8usize.checked_add((w as usize).checked_mul(h as usize)?.checked_mul(4)?)?;
        if bytes.len() != expected_len {
            return None;
        }
        let mut data = Vec::with_capacity(w as usize * h as usize);
        for chunk in bytes[8..].chunks_exact(4) {
            data.push(f32::from_le_bytes(chunk.try_into().ok()?));
        }
        Some((w, h, data))
    }

    pub fn save_map(
        &self,
        source_hash: &str,
        kind: &str,
        model_id: &str,
        width: u32,
        height: u32,
        data: &[f32],
    ) -> Result<()> {
        if data.len() != width as usize * height as usize {
            anyhow::bail!("cache map length mismatch");
        }
        let path = self.entry_path(source_hash, kind, model_id);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create cache dir {}", parent.display()))?;
        }
        let mut bytes = Vec::with_capacity(8 + data.len() * 4);
        bytes.extend_from_slice(&width.to_le_bytes());
        bytes.extend_from_slice(&height.to_le_bytes());
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&path, bytes)
            .with_context(|| format!("failed to write cache entry {}", path.display()))?;
        Ok(())
    }
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let bytes =
        fs::read(path).with_context(|| format!("failed to read {} for hashing", path.display()))?;
    Ok(sha256_bytes(&bytes))
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_cached_map() {
        let dir = tempfile::tempdir().unwrap();
        let cache = DiskCache::new(dir.path().to_path_buf());
        let data = vec![0.0, 0.25, 0.75, 1.0];
        let hash = sha256_bytes(b"sample-image");
        cache.save_map(&hash, "matte", "birefnet-general", 2, 2, &data).unwrap();
        let loaded = cache.load_map(&hash, "matte", "birefnet-general").unwrap();
        assert_eq!(loaded, (2, 2, data));
    }
}
