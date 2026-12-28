import AppKit
import Foundation
import ServiceManagement
import SwiftUI

@MainActor
final class MakoHybridAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuItemValidation {
    private let store: MakoStore
    private var window: NSWindow!
    private var statusItem: NSStatusItem!
    private var popover: NSPopover!
    private var isQuitting = false

    private var launchAtLoginMenuItem: NSMenuItem?
    private var keepInMenuBarMenuItem: NSMenuItem?
    private var hideDockMenuItem: NSMenuItem?

    init(store: MakoStore) {
        self.store = store
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        configureMainMenu()

        store.onResidencyPrefsChanged = { [weak self] in
            self?.syncResidencyState()
        }

        let rootView = MakoRootView(store: store)
        let host = NSHostingView(rootView: rootView)
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1280, height: 850),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = store.appDisplayName
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.minSize = NSSize(width: 940, height: 640)
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.contentView = host
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        setupMenuBarPopover()
        syncResidencyState()
        store.start()
    }

    private func setupMenuBarPopover() {
        popover = NSPopover()
        popover.behavior = .transient
        popover.contentSize = NSSize(width: 344, height: 430)
        let popRoot = MenuBarPopoverView(
            store: store,
            onOpenMainWindow: { [weak self] in
                self?.popover.performClose(nil)
                self?.showMainWindow()
            },
            onQuit: { [weak self] in
                self?.popover.performClose(nil)
                self?.quitApp()
            }
        )
        popover.contentViewController = NSHostingController(rootView: popRoot)

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let btn = statusItem.button {
            btn.image = NSImage(systemSymbolName: "shippingbox", accessibilityDescription: store.appDisplayName)
            btn.action = #selector(togglePopover(_:))
            btn.target = self
        }
    }

    @objc private func togglePopover(_ sender: AnyObject?) {
        guard let btn = statusItem.button else { return }
        if popover.isShown {
            popover.performClose(sender)
        } else {
            store.refreshLaunchAtLoginStatus()
            popover.show(relativeTo: btn.bounds, of: btn, preferredEdge: .minY)
            NSApp.activate(ignoringOtherApps: true)
        }
    }

    @objc private func showMainWindow() {
        if NSApp.activationPolicy() != .regular {
            NSApp.setActivationPolicy(.regular)
        }
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func syncResidencyState() {
        launchAtLoginMenuItem?.state = store.launchAtLogin ? .on : .off
        keepInMenuBarMenuItem?.state = store.keepInMenuBar ? .on : .off
        hideDockMenuItem?.state = store.hideDockInBackground ? .on : .off

        guard let win = window else { return }
        if !win.isVisible && store.keepInMenuBar {
            let desired: NSApplication.ActivationPolicy = store.hideDockInBackground ? .accessory : .regular
            if NSApp.activationPolicy() != desired {
                NSApp.setActivationPolicy(desired)
            }
        } else if win.isVisible && NSApp.activationPolicy() != .regular {
            NSApp.setActivationPolicy(.regular)
        }
    }

    @objc private func toggleLaunchAtLogin() {
        store.setLaunchAtLogin(!store.launchAtLogin)
    }

    @objc private func toggleKeepInMenuBar() {
        store.setKeepInMenuBar(!store.keepInMenuBar)
    }

    @objc private func toggleHideDockInBackground() {
        store.setHideDockInBackground(!store.hideDockInBackground)
    }

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        if menuItem.action == #selector(toggleLaunchAtLogin) {
            store.refreshLaunchAtLoginStatus()
            menuItem.state = store.launchAtLogin ? .on : .off
            return true
        }
        if menuItem.action == #selector(toggleKeepInMenuBar) {
            menuItem.state = store.keepInMenuBar ? .on : .off
            return true
        }
        if menuItem.action == #selector(toggleHideDockInBackground) {
            menuItem.state = store.hideDockInBackground ? .on : .off
            return store.keepInMenuBar
        }
        return true
    }

    @objc private func openAbout() {
        NSApp.orderFrontStandardAboutPanel(options: [
            .applicationName: store.appDisplayName,
            .applicationVersion: store.appState?.version ?? "1.0.0",
            .credits: NSAttributedString(string: "混合原生 macOS 本地模型工作台与 Metal 4 推理引擎。\n凭证与会话只保存在本机。"),
        ])
    }

    @objc private func menuCheckForUpdates() {
        showMainWindow()
        store.activeSheet = .updater
        Task { await store.checkForUpdates() }
    }

    @objc private func quitApp() {
        isQuitting = true
        NSApp.terminate(nil)
    }

    @objc private func selectSectionFromMenu(_ sender: NSMenuItem) {
        guard let raw = sender.representedObject as? String,
              let target = SidebarSection(rawValue: raw) else { return }
        showMainWindow()
        store.section = target
        if target == .overview {
            Task { await store.refreshDashboard() }
        }
    }

    @objc private func menuRefresh() {
        Task {
            await store.refreshAll(includeHub: true)
            if store.section == .chat { store.chatController.notifyStateChanged() }
        }
    }

    @objc private func menuNewChat() {
        showMainWindow()
        store.openChat(withAlias: nil)
    }

    @objc private func menuOpenModelHub() {
        showMainWindow()
        store.section = .models
        store.activeSheet = .modelHub
    }

    private func configureMainMenu() {
        let main = NSMenu()
        let appItem = NSMenuItem()
        main.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "关于 \(store.appDisplayName)", action: #selector(openAbout), keyEquivalent: "")
        appMenu.addItem(withTitle: "检查更新…", action: #selector(menuCheckForUpdates), keyEquivalent: "u")
        appMenu.addItem(NSMenuItem.separator())

        let loginItem = NSMenuItem(title: "开机自启", action: #selector(toggleLaunchAtLogin), keyEquivalent: "")
        loginItem.state = store.launchAtLogin ? .on : .off
        appMenu.addItem(loginItem)
        launchAtLoginMenuItem = loginItem

        let menuBarItem = NSMenuItem(title: "关闭窗口保留在菜单栏", action: #selector(toggleKeepInMenuBar), keyEquivalent: "")
        menuBarItem.state = store.keepInMenuBar ? .on : .off
        appMenu.addItem(menuBarItem)
        keepInMenuBarMenuItem = menuBarItem

        let hideDockItem = NSMenuItem(title: "后台隐藏程序坞图标", action: #selector(toggleHideDockInBackground), keyEquivalent: "")
        hideDockItem.state = store.hideDockInBackground ? .on : .off
        appMenu.addItem(hideDockItem)
        hideDockMenuItem = hideDockItem

        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "打开工作台", action: #selector(showMainWindow), keyEquivalent: "0")
        appMenu.addItem(withTitle: "隐藏 \(store.appDisplayName)", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "退出 \(store.appDisplayName)", action: #selector(quitApp), keyEquivalent: "q")
        for item in appMenu.items where item.action != #selector(NSApplication.hide(_:)) {
            item.target = self
        }
        appItem.submenu = appMenu

        let editItem = NSMenuItem()
        editItem.title = "编辑"
        main.addItem(editItem)
        let editMenu = NSMenu(title: "编辑")
        for (title, action, key) in [
            ("撤销", Selector(("undo:")), "z"),
            ("剪切", #selector(NSText.cut(_:)), "x"),
            ("复制", #selector(NSText.copy(_:)), "c"),
            ("粘贴", #selector(NSText.paste(_:)), "v"),
            ("全选", #selector(NSText.selectAll(_:)), "a"),
        ] {
            editMenu.addItem(withTitle: title, action: action, keyEquivalent: key)
        }
        editItem.submenu = editMenu

        let viewItem = NSMenuItem()
        viewItem.title = "视图"
        main.addItem(viewItem)
        let viewMenu = NSMenu(title: "视图")
        let navBindings: [(SidebarSection, String)] = [
            (.overview, "1"), (.models, "2"), (.accounts, "3"),
            (.activity, "4"), (.chat, "5"), (.integrate, "6"),
        ]
        for (sec, key) in navBindings {
            let item = NSMenuItem(title: sec.title, action: #selector(selectSectionFromMenu(_:)), keyEquivalent: key)
            item.representedObject = sec.rawValue
            item.target = self
            viewMenu.addItem(item)
        }
        viewMenu.addItem(NSMenuItem.separator())
        let refreshItem = NSMenuItem(title: "刷新状态", action: #selector(menuRefresh), keyEquivalent: "r")
        refreshItem.target = self
        viewMenu.addItem(refreshItem)
        viewItem.submenu = viewMenu

        let actionItem = NSMenuItem()
        actionItem.title = "操作"
        main.addItem(actionItem)
        let actionMenu = NSMenu(title: "操作")
        let newChatItem = NSMenuItem(title: "新建对话", action: #selector(menuNewChat), keyEquivalent: "n")
        newChatItem.target = self
        actionMenu.addItem(newChatItem)
        let hubItem = NSMenuItem(title: "下载本地 GGUF 模型…", action: #selector(menuOpenModelHub), keyEquivalent: "D")
        hubItem.keyEquivalentModifierMask = [.command, .shift]
        hubItem.target = self
        actionMenu.addItem(hubItem)
        actionItem.submenu = actionMenu

        NSApp.mainMenu = main
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if isQuitting {
            return true
        }
        if store.keepInMenuBar {
            sender.orderOut(nil)
            if store.hideDockInBackground {
                NSApp.setActivationPolicy(.accessory)
            }
            return false
        }
        isQuitting = true
        NSApp.terminate(nil)
        return true
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showMainWindow()
        return true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        isQuitting = true
        return .terminateNow
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        !store.keepInMenuBar
    }

    func applicationWillTerminate(_ notification: Notification) {
        isQuitting = true
        store.shutdown()
    }
}

@main
enum MakoApp {
    @MainActor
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

        let store = MakoStore(
            servicePort: servicePort,
            nativePort: nativePort,
            dataSubdir: dataSubdir,
            appDisplayName: appDisplayName
        )
        let app = NSApplication.shared
        let delegate = MakoHybridAppDelegate(store: store)
        app.delegate = delegate
        app.run()
    }
}
