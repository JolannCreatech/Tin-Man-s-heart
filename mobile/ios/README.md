# Diastole iOS

Project home for the future SwiftUI application.

When implementation starts, this directory will contain:

```
Diastole.xcodeproj
Diastole/
├── App/
├── Models/
├── Services/       API client, WebSocket client, cache
├── Views/
├── ViewModels/
└── Resources/
```

Planned technology: **Swift + SwiftUI**. The app talks to the Mac server over
HTTP/WebSocket, caches library/history locally, and configures the ESP32 player
over BLE. It does not run the music engine.
