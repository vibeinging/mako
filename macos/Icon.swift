import AppKit
let dir = CommandLine.arguments[1]
for size in [16, 32, 64, 128, 256, 512, 1024] {
    let image = NSImage(size: NSSize(width: size, height: size))
    image.lockFocus()
    let s = CGFloat(size)
    NSColor(calibratedRed: 0.96, green: 0.97, blue: 0.98, alpha: 1).setFill()
    NSBezierPath(roundedRect: NSRect(x: s*0.07, y: s*0.07, width: s*0.86, height: s*0.86), xRadius: s*0.2, yRadius: s*0.2).fill()
    let box = NSBezierPath()
    box.move(to: NSPoint(x: s*0.26, y: s*0.64)); box.line(to: NSPoint(x: s*0.5, y: s*0.77)); box.line(to: NSPoint(x: s*0.74, y: s*0.64)); box.line(to: NSPoint(x: s*0.74, y: s*0.36)); box.line(to: NSPoint(x: s*0.5, y: s*0.23)); box.line(to: NSPoint(x: s*0.26, y: s*0.36)); box.close()
    NSColor(calibratedRed: 0.12, green: 0.17, blue: 0.22, alpha: 1).setFill(); box.fill()
    let lines = NSBezierPath(); lines.lineWidth = max(1, s*0.017); lines.lineCapStyle = .round; lines.lineJoinStyle = .round
    lines.move(to: NSPoint(x: s*0.27, y: s*0.635)); lines.line(to: NSPoint(x: s*0.5, y: s*0.5)); lines.line(to: NSPoint(x: s*0.73, y: s*0.635)); lines.move(to: NSPoint(x: s*0.5, y: s*0.5)); lines.line(to: NSPoint(x: s*0.5, y: s*0.245)); lines.move(to: NSPoint(x: s*0.38, y: s*0.7)); lines.line(to: NSPoint(x: s*0.62, y: s*0.56)); lines.line(to: NSPoint(x: s*0.62, y: s*0.31))
    NSColor.white.setStroke(); lines.stroke()
    image.unlockFocus()
    let rep = NSBitmapImageRep(data: image.tiffRepresentation!)!
    try rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: dir).appendingPathComponent("\(size).png"))
}
