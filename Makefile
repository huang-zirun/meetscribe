.PHONY: build probe test install-launchagent uninstall-launchagent

build:
	@./scripts/build_app.sh

probe: build
	@./build/MeetScribe.app/Contents/MacOS/MeetScribeRecorder probe

permissions: build
	@./build/MeetScribe.app/Contents/MacOS/MeetScribeRecorder permissions

test:
	@python3 -m unittest discover -s tests -v

install-launchagent: build
	@./scripts/install_launchagent.sh

uninstall-launchagent:
	@launchctl bootout gui/$$(id -u)/com.huangzirun.meetscribe 2>/dev/null || true
	@rm -f ~/Library/LaunchAgents/com.huangzirun.meetscribe.plist
	@echo "已卸载 LaunchAgent"
