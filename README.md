# 小安 · Humanlike

Jetson Orin Nano 8 GB 上的國語、粵語、英語助手。手機用 HTTPS 網頁收音與播放；Silero VAD、SenseVoice Small INT8、Qwen 2.5 1.5B Q4（llama.cpp / Vulkan Orin GPU）、Kokoro v1.1 和粵語 VITS 全部在 Jetson 推論，不使用雲端語音或 LLM API。

![小安通話畫面：準備通話、連線碼、聲音與注意力設定](docs/ui.png)

## 開始通話

1. 手機用 Safari 或 Chrome 開啟 Pinggy 的 `https://` 網址。如果看到 Pinggy 的中繼頁，選擇繼續。
2. 輸入 Jetson 連線碼，按一次「開始通話」並允許麥克風。之後不需再按住任何按鈕。
3. 說「小安，你是誰？」或「小安」，接下來約 25 秒內可以免喚醒接著聊。也可用「Hey Nova」喚醒。AI 說話時可以插話。旁聽時不會顯示未接受的音訊逐字稿。
4. 「用廣東話回答」「用英文回答」切換對話語言；「換成國語」切回。粵語 VITS 只有一種聲線，輸出重採樣至 24 kHz。國語和英語可選男聲、女聲。
5. 「注意力」可選喚醒後對話、免喚醒的語意判斷、或直接對話。沒回應時，旁聽提示會區分未喚醒、聽不清楚、或判斷為旁聊。「直接對話」會回應其他人聲，不做旁聊過濾。
6. 「語意情緒」可選禮貌、有點不悅、開心、悲傷，另有 0.75×–1.40× 語速；語氣來自本機 LLM 的措辭及 Kokoro 的語速調整，並非獨立的情緒聲學模型。
7. 通話中斷時，仍開著的頁面會用事先載入的三語語音提示，並自動重連。斷線期間的話不錄存或補送。暫停時不播提示。若音檔尚未載完、頁面已關閉或瀏覽器在背景暫停音訊，可能無法播放提示。隧道本身到期時要使用新網址。

## 記憶和暫停

- 「小安，我叫小明」「我是誰」「剛才聊到哪」可以直接記名或回想，不需要等語言模型。網頁會替同一瀏覽器和網址產生隨機識別碼。若要跨 Pinggy 網址或裝置，從第一次通話就展開「Jetson 記憶」，每次填入相同的私人記憶碼（至少 12 字，和連線碼不同）。不同碼不會合併。知道兩個碼的人可存取該記憶；共用瀏覽器請使用自己的記憶碼。
- Jetson 的 `.runtime/memory/` 以 SQLite 保存名字、暫停狀態及最近 500 輪已播放完的對話文字，不保存音檔和聲紋。非新聞問答以 FTS5 比對中文字對、英文詞，取近期與相關紀錄給 Qwen 參考。這是關鍵詞式 RAG，不保證找得到同義改寫。說「小安，清除所有記憶」清除目前這份紀錄。
- 「小安，你休息一下，我們跟別人聊天」「先等一下，我不要回話」會保持安靜，直到下次喚醒；即使改注意力模式也不解除。此時麥克風仍傳輸聲音供本機判斷喚醒詞，不保存旁聊。要停止送出音訊請按靜音。再次叫「小安」會隨機播放回來的短句，也可接著問問題。

## Jetson 安裝／重啟

需求：Jetson Orin、64 位元 Ubuntu 24.04、可用的 NVIDIA Vulkan 驅動、Python 3.12、curl、SSH 和 systemd 使用者服務。`setup-jetson.sh` 會用 apt 補上 `python3-venv`、`ffmpeg`、`bzip2` 等套件（需要 sudo），再用 pip 安裝 `requirements.txt`（含 `yt-dlp`）。首次下載模型、建立語助詞快取需要一些時間。

```bash
cd ~/humanlike
bash setup-jetson.sh
bash deploy-services.sh
curl -fsS http://127.0.0.1:8080/api/health
bash pinggy.sh
```

`.runtime/settings.env` 有 `HUMANLIKE_CODE`，是網頁連線碼，不是 Jetson 或 GitHub 密碼。免費 Pinggy 隧道約 60 分鐘後到期。`bash pinggy.sh` 會把新網址印在終端機。若改由使用者服務在背景開隧道，工作目錄必須是專案根目錄，網址在該服務的 journal，例如：

```bash
systemd-run --user --unit=humanlike-pinggy --working-directory="$HOME/humanlike" bash pinggy.sh
journalctl --user -u humanlike-pinggy -o cat | grep -o 'https://[a-z0-9-]*\.free\.pinggy\.net' | tail -1
```

另可直接在 Jetson 桌面開啟 `http://127.0.0.1:8080`，在系統音效設定選擇 USB 麥克風和喇叭，再進入網頁。瀏覽器對 loopback 也允許取用麥克風。此方式共用同一條語音管線，不需要 Pinggy；目前沒有無畫面 USB 音訊 daemon。

`systemctl --user status humanlike-web humanlike-llama` 查看服務。`journalctl --user` 或專案的 `.runtime/web.log`、`.runtime/llama.log` 可診斷問題。只有網頁服務被轉發；模型埠和搜尋埠都只綁 `127.0.0.1`。預設只允許一個通話，同一時間不會混用不同裝置的音訊。

## 選用：上網查資料

```bash
bash setup-search.sh
# 在 .runtime/settings.env 增加：
# SEARXNG_URL=http://127.0.0.1:8888
systemctl --user restart humanlike-web
```

說「小安，幫我搜尋 Jetson Orin Nano 的硬體規格」。SearXNG 在 Jetson 上向外部搜尋引擎送文字查詢，再由本機 Qwen 摘要。查詢時先播放快取的提示音，來源會出現在「對話文字」。沒配置搜尋、上游限流或查不到時，會把無結果狀態傳給本機模型。

## 新聞、聲紋與聽不清楚

- **新聞**：說「小安，今天有什麼新聞」或「幫我查台積電的最新新聞」。國語優先取 iThome、中央社、自由時報，粵語再加上香港電台，英語取 BBC；同時讀 Google 新聞的科技與世界主題。近 48 小時、有摘要的項目快取 3 分鐘，排序先科技再世界。指定主題也會查 Google 新聞搜尋，並在有設定時送文字至 SearXNG。可用 `NEWS_RSS_URL` 改為只讀自有 RSS，需有日期和摘要。小安先說會晚點回，約 1.5 秒後用本機 Qwen 轉述，不把標題當正文擴寫。中途若插入別的問題，先回答那個問題；說「繼續」才接著講剛才查到的新聞。補充限這通電話內 10 分鐘，不會自動插進下一句無關的回答。連不上時播快取離線短句。模型摘要仍可能有誤，重要資訊請看原文。
- **播音樂與播快訊**：同一個指令代理。說「播音樂」或「放一首歌」會從已存的歌裡隨機播；說「播放七里香」這類歌名會找那一首。還沒下載過時先說「我找音樂下載中，請等一下。」，由背景程序用 `yt-dlp` 從 YouTube 抓流行 K-pop、西洋、日文或華語音源（`ffmpeg` 轉成 24 kHz）。下載完成後，要等正在講的這段結束，下一句才問要不要播；說好就播，說不用就先不播。說「播新聞」「播放 CNN 新聞」或「BBC news」會抓 CNN、BBC 新聞或 podcast 的一段快訊，從約第 8 秒播大約一分鐘。講笑話、口述新聞，以及這段快訊時，聽到其他話不會中途切斷；要停請說「請停止」或「不要講了」。其他時候插話會先說「你好像有其他問題，我先停止說話。」音檔存在 `.runtime/music/`，不進 git。
- **旅遊**：沒指定地點時會先建議一日行程，不先追問。中途可以插話改目的地。
- **等待**：若快取開場或一段語音播完後仍在等推論，最多再補一次短語，例如「嗯哼」或「Got it」。
- **開頭前導語**：中英文各 10 句（嗯，讓我想想／等我一下喔／Hmm, let me think…），依「語意情緒」挑對應語氣，且不會連續兩次重複；`filler:*` 音檔都預先合成。
- **語意情緒**：不需要重連，改完下一句回覆就套用，頁面會顯示「已套用」。情緒會改 LLM 的口吻、說話速度與前導語。
- **聲紋延續對話**：喚醒後，小安用本機 CAM++ 聲紋（`models/speaker/`）記住說話者。之後在免喚醒對話時，若聲紋相似度 ≥ `SPEAKER_SAME`（0.55），或 ≥ `SPEAKER_MID`（0.47）且音量差在 `VOLUME_TOLERANCE_DB`（9 dB）內，就視為在跟它說話；< `SPEAKER_DIFFERENT`（0.35）視為別人；中間灰區才交給語意判斷。「反應時間分析」會顯示聲紋相似度與音量差，用來在你的麥克風上調門檻。
- **聽不清楚**：對話中（或「直接對話」）遇到背景音樂／掌聲、有長度卻辨識不出字，或同一句話前後聲紋差很多（`SPEAKER_MIXED`，0.20）時，會說「我沒聽清楚，請再說一次」之類 8 句之一，5 秒內不重複。待機中的旁聽仍保持安靜。限制：兩個人同時大聲說話時，聲紋通常偏向較大聲者，不一定能偵測到。

## 實作範圍

- 瀏覽器使用 AudioWorklet 同步傳送 16 kHz PCM、播放 24 kHz 音訊，要求啟用瀏覽器的 AEC、降噪和自動增益。Silero 過濾不似人聲的音訊，VAD 連續偵測到人聲後可取消工作及清空手機正在排程的音訊。
- 喚醒詞目前走本機 ASR；未喚醒不會把旁白交給回覆模型。喚醒後，語意路由會排除明顯對別人說的話，但無法只靠單支麥克風確認說話者或視線。旁人插話仍可能先切掉播放，再被路由判定為旁聽。
- 端點以 Silero 靜音閾值（約 480 ms）決定，ASR 在句尾辨識。LLM 以 token 串流，Kokoro 按句／短語合成；不是端到端音訊模型。`.runtime/web.log` 分別量 VAD 端點到首段音訊及首段正式回覆，不包含前段靜音、手機／網路緩衝。
- 「反應時間分析」顯示本輪錄音區段、句尾靜音設定、WebSocket 往返時間、辨識、注意力、搜尋、LLM 首字、首段 TTS 及播放排程。網路不是上／下行單獨值，並行的階段也不宜直接相加。Qwen 使用 Orin Vulkan GPU，Silero、SenseVoice 和 Kokoro 在 Jetson CPU 本機跑。
- 麥克風音訊不寫入磁碟。Pinggy 有終止 HTTPS 連線，透過它傳送的通話音訊仍會經過 Pinggy；本機桌面的 loopback 模式不經外部中繼。
- `VAD_THRESHOLD` 可在 `.runtime/settings.env` 調整（預設 `0.65`），`FILLER_SECONDS` 預設 `0.5`（超過就先播 10 句隨機前導語之一）。不同麥克風／喇叭、風扇與空間要實測，不能用合成音訊測試代替。

## 測試

```bash
.venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=. .venv/bin/python tests/make_audio.py .runtime/test-audio
set -a; source .runtime/settings.env; set +a
.venv/bin/python tests/smoke.py http://127.0.0.1:8080 .runtime/test-audio --search
.venv/bin/python -m tests.live_voiceprint http://127.0.0.1:8080 .runtime/test-audio   # 新聞、聲紋、他人；加 --offline 測離線
.venv/bin/python -m tests.live_memory   # 本機兩次 WebSocket 通話，使用獨立的測試記憶
```

未啟用搜尋就省略 `--search`。也可用 Pinggy URL 測真正的遠端 WSS。
`tests/browser_smoke.py` 另外可用 Playwright 和 Google Chrome 測手機尺寸的麥克風、音訊播放與通話控制。
`tests/browser_reconnect.py` 可用合成麥克風音檔驗證連線中斷後的語音、重連與時間面板。加 `--silent` 可模擬 WebSocket 沒關閉、但伺服器不再回傳訊息。`offline_pack.py` 以本機 Kokoro 重建斷線音檔。
