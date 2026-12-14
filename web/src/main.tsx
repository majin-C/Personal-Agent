import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./index.css";

// 局域网入口只挂载网页控制台，不加载桌面桥、账号引导和跨设备状态。
ReactDOM.createRoot(document.getElementById("root")!).render(<React.StrictMode><App /></React.StrictMode>);
