use candle_core::Device;

/// Format a byte count as a human-readable string using binary units.
pub fn format_size(bytes: u64) -> String {
    const UNITS: &[&str] = &["B", "KB", "MB", "GB", "TB", "PB"];
    let mut value = bytes as f64;
    let mut unit_index = 0;
    while value >= 1024.0 && unit_index + 1 < UNITS.len() {
        value /= 1024.0;
        unit_index += 1;
    }
    format!("{:.2} {}", value, UNITS[unit_index])
}

pub(crate) fn pick_device() -> anyhow::Result<Device> {
    if candle_core::utils::metal_is_available() {
        Ok(Device::new_metal(0)?)
    } else if candle_core::utils::cuda_is_available() {
        Ok(Device::new_cuda(0)?)
    } else {
        Ok(Device::Cpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_size_formats_zero_bytes() {
        assert_eq!(format_size(0), "0.00 B");
    }

    #[test]
    fn format_size_formats_each_binary_unit() {
        assert_eq!(format_size(1), "1.00 B");
        assert_eq!(format_size(1023), "1023.00 B");
        assert_eq!(format_size(1024), "1.00 KB");
        assert_eq!(format_size(1024 * 1024), "1.00 MB");
        assert_eq!(format_size(1024u64.pow(3)), "1.00 GB");
        assert_eq!(format_size(1024u64.pow(4)), "1.00 TB");
        assert_eq!(format_size(1024u64.pow(5)), "1.00 PB");
    }

    #[test]
    fn format_size_does_not_overflow_past_pb() {
        // 1024^6 would saturate at PB (last unit), so the loop must stop.
        let s = format_size(1024u64.pow(6));
        assert!(s.ends_with("PB"), "expected PB suffix, got: {s}");
    }

    #[test]
    fn format_size_rounds_fractional_values() {
        assert_eq!(format_size(1536), "1.50 KB");
        assert_eq!(format_size(5 * 1024 * 1024 + 256 * 1024), "5.25 MB");
    }
}
