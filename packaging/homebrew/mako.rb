cask "mako" do
  version "__VERSION__"
  sha256 "__SHA256__"

  url "https://github.com/vibeinging/mako/releases/download/v#{version}/Mako-#{version}-macos-arm64.zip",
      verified: "github.com/vibeinging/mako/"
  name "Mako"
  desc "Local macOS AI model workbench and native Metal inference engine"
  homepage "https://github.com/vibeinging/mako"

  depends_on macos: ">= :ventura"
  depends_on arch: :arm64

  app "Mako.app"

  zap trash: [
    "~/Library/Application Support/Mako",
    "~/Library/Caches/Mako",
    "~/Library/Logs/Mako",
    "~/Library/Preferences/dev.mako.desktop.plist",
  ]
end
