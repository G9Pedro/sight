class Sight < Formula
  desc "Standalone Rust spatial geometry and sub-inch 3D reconstruction CLI"
  homepage "https://github.com/sight-cli/sight"
  version "0.1.0"
  license "MIT"

  # Placeholder SHA-256 digests below are substituted automatically by
  # .github/workflows/release.yml from SHA256SUMS.txt on each tagged release.
  # Keep the trailing `# <rust-target>` comments intact for deterministic CI updates.
  on_macos do
    on_arm do
      url "https://github.com/sight-cli/sight/releases/download/v#{version}/sight-v#{version}-aarch64-apple-darwin.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000" # aarch64-apple-darwin
    end

    on_intel do
      url "https://github.com/sight-cli/sight/releases/download/v#{version}/sight-v#{version}-x86_64-apple-darwin.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000" # x86_64-apple-darwin
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/sight-cli/sight/releases/download/v#{version}/sight-v#{version}-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000" # aarch64-unknown-linux-gnu
    end

    on_intel do
      url "https://github.com/sight-cli/sight/releases/download/v#{version}/sight-v#{version}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000" # x86_64-unknown-linux-gnu
    end
  end

  def install
    bin.install "sight"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/sight --version")
  end
end
