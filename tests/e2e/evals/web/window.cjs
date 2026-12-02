// A bare Electron window for the Evaluation Lab e2e test: it opens about:blank and the test
// points it at the web dev server once its API routes are in place. No preload, no Node.
const { app, BrowserWindow } = require('electron');

app.whenReady().then(() => {
  const win = new BrowserWindow({
    width: 1280,
    height: 900,
    show: false,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false },
  });
  void win.loadURL('about:blank');
});
app.on('window-all-closed', () => {
  app.quit();
});
