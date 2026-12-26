class Quokka < Formula
  desc "Security scanner and backdoor forensics engine for open-weight AI models"
  homepage "https://github.com/MR-pentestGuy/Quokka"
  # Populate `sha256` with the release tarball checksum upon tagging v0.1.0.
  url "https://github.com/MR-pentestGuy/Quokka/archive/refs/tags/v0.1.0.tar.gz"
  license "Apache-2.0"
  head "https://github.com/MR-pentestGuy/Quokka.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args
  end

  test do
    assert_match "QUOKKA RULE CATALOG", shell_output("#{bin}/quokka rules")
    output = shell_output("#{bin}/quokka bench --json")
    assert_match "\"false_positives\": 0", output
    assert_match "\"false_negatives\": 0", output
  end
end
