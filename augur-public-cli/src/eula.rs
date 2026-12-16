// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

pub const PUBLIC_RUNTIME_NAME: &str = "augur-public-cli";
pub const PUBLIC_RUNTIME_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const PUBLIC_LICENSE_ID: &str = "Apache-2.0";
pub const APACHE_LICENSE_TEXT: &str = include_str!("../LICENSE");

pub fn format_version_banner() -> String {
    format!(
        "{PUBLIC_RUNTIME_NAME} {PUBLIC_RUNTIME_VERSION} ({PUBLIC_LICENSE_ID}, Copyright 2026 Augmentation AI)"
    )
}
