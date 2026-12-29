class AugurAi < Formula
  desc "Augur Rust worker for Linux x86_64"
  homepage "https://github.com/augmentation-ai/Augur"
  url "https://github.com/augmentation-ai/Augur/releases/download/v0.5.0/augur",
      using: :nounzip
  version "0.5.0"
  sha256 "c7895fa7eb62c25156d36e61cdc096bd1ff0dff0bdce83b739384753e8edd72f"
  license "Apache-2.0"

  depends_on :linux
  depends_on arch: :x86_64

  def install
    bin.install "augur"
  end

  test do
    assert_match "augur 0.1.0", shell_output("#{bin}/augur --version")
  end
end
