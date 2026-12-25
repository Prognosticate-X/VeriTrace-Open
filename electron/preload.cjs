const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('veritraceDesktop', {
  isElectron: true,
  edition: 'open',
  platform: process.platform,
  minimize: () => ipcRenderer.invoke('window:minimize'),
  toggleMaximize: () => ipcRenderer.invoke('window:toggleMaximize'),
  close: () => ipcRenderer.invoke('window:close'),
  isMaximized: () => ipcRenderer.invoke('window:isMaximized'),
  onMaximizedChange: (cb) => {
    const handler = (_event, val) => cb(Boolean(val));
    ipcRenderer.on('window:maximized-changed', handler);
    return () => ipcRenderer.removeListener('window:maximized-changed', handler);
  },
  getInfo: () => ipcRenderer.invoke('app:getInfo'),
  saveFile: (payload) => ipcRenderer.invoke('dialog:saveFile', payload),
  exportPdf: (payload) => ipcRenderer.invoke('dialog:exportPdf', payload),
  openExternal: (url) => ipcRenderer.invoke('shell:openExternal', url),
});
