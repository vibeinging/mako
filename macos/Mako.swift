import AppKit
import Foundation

@main
enum MakoApp {
    static func main() {
        // Refuse service arguments if a packaging error ever launches the UI as the backend.
        if CommandLine.arguments.contains("--parent") {
            fputs("The native window cannot run as the model service.\n", stderr)
            exit(2)
        }

        let servicePort = (Bundle.main.object(forInfoDictionaryKey: "MakoPort") as? Int)
            ?? (Bundle.main.object(forInfoDictionaryKey: "ModelDockPort") as? Int)
            ?? 17321
        let nativePort = (Bundle.main.object(forInfoDictionaryKey: "MakoNativePort") as? Int)
            ?? (Bundle.main.object(forInfoDictionaryKey: "ModelDockNativePort") as? Int)
            ?? 17322
        let dataSubdir = (Bundle.main.object(forInfoDictionaryKey: "MakoDataSubdir") as? String)
            ?? (Bundle.main.object(forInfoDictionaryKey: "ModelDockDataSubdir") as? String)
            ?? "Mako"
        let appDisplayName = (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String) ?? "Mako"

        var serviceEnv: [String: String] = [
            "MAKO_APP_NAME": appDisplayName,
            "MAKO_PORT": String(servicePort),
            "MAKO_NATIVE_PORT": String(nativePort),
        ]
        if dataSubdir != "Mako",
           let supportDir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            serviceEnv["MAKO_DATA_DIR"] = supportDir.appendingPathComponent(dataSubdir).path
        }

        let config = DesktopShellConfig(
            appDisplayName: appDisplayName,
            version: "0.4.0",
            aboutCredits: "原生 macOS 本地模型网关与 Metal 4 推理引擎。\n凭证只保存在本机。",
            serviceExecutableRelativePath: "Contents/MacOS/mako-service",
            serviceArguments: [
                "serve",
                "--parent", String(ProcessInfo.processInfo.processIdentifier),
                "--port", String(servicePort),
                "--native-port", String(nativePort),
            ],
            serviceEnvironment: serviceEnv,
            expectedPort: servicePort,
            themeDefaultsKey: "MakoTheme",
            legacyThemeDefaultsKey: "ModelDockTheme",
            legacyThemeJSGlobal: "MakoNativeTheme",
            statusSymbolName: "shippingbox"
        )
        runDesktopShell(config)
    }
}
