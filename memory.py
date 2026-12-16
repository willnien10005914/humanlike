"""Local, profile-scoped retrieval. Never index mic frames or rejected speech."""
import hashlib
import json
import re
import sqlite3


NAME = re.compile(
    r"^(?:(?:你好|嗨|請你記住|幫我記住|請記住|記住|記得|你可以)[，,！!。\s]*)*"
    r"(?:我的名字(?:叫做|叫|是)|我(?:叫做|名叫|叫)|叫我|我係|我是|my name is\b|call me\b|i am\b|i['’]m\b)\s*"
    r"([a-z][a-z'-]{0,23}(?: [a-z][a-z'-]{0,23})?|[\u3400-\u9fff]{1,5})"
    r"(?=$|[，,。.!！、])", re.I)
FRIEND = re.compile(
    r"(?:我(?:有)?(?:一個|個)?(?:的|嘅)?(?:好)?朋友)(?:的名字|個名)?(?:叫做|叫|是|係|名叫)\s*"
    r"([a-z][a-z'-]{0,23}|[\u3400-\u9fff]{1,5})"
    r"(?=$|[，,。.!！、])", re.I)
ASK_FRIEND = re.compile(
    r"我(?:的|嘅)?朋友(?:叫(?:什麼|甚麼|咩|啥)|的名字|個名|是誰|係邊個)|"
    r"what(?:'s| is) my friend(?:'s)? name", re.I)
LOOP_REPLY = re.compile(r"我會記住|你的朋友|朋友的名字|your friend(?:'s)? name", re.I)
NAME_ACK = re.compile(r"我記住了，你叫|記住喇，你叫|I'll remember you as|你的朋友叫|你朋友叫|your friend is", re.I)
QUESTION = re.compile(r"[?？]|什麼|怎麼|為何|為什麼|新聞|嗎|what|how|why", re.I)
WHO = re.compile(r"我是誰|我係邊個|我叫(?:什麼|甚麼|咩|啥)|我(?:的|嘅)?名字(?:是|係|叫)?(?:什麼|甚麼|咩)|"
                 r"還記得我的名字|who am i\b|what(?:'s| is) my name|remember my name", re.I)
RECAP = re.compile(r"(?:剛才|剛剛|之前|上次|頭先|前面|上回).{0,8}(?:聊|講|說|傾|談|問)(?:了|到|過|的)?"
                   r"(?:哪|什麼|咩|邊|啥)|where were we|what did (?:we|i) (?:discuss|say|talk|ask)", re.I)
FORGET = re.compile(r"(?:請)?(?:清除|清空|刪除|忘掉)(?:我(?:的)?|全部|所有|對話|的)*(?:記憶|對話紀錄)|"
                    r"forget everything|clear (?:my |your )?memory", re.I)


ASKS_NAME = re.compile(r"你叫[什甚咩啥]|叫咩名|你(?:的|個)名|what(?:'s| is) your name", re.I)


def introduction(text):
    m = NAME.match(text)
    if not m:
        return ""
    value = m[1].strip()
    if re.search(r"中文|英文|英語|國語|普通話|廣東話|粵語|廣州話", value):
        return ""
    if re.search(r"誰|邊個|什麼|一個|不是|想|要|來自|覺得|喜歡|今天|怎麼|請|說|朋友|[了嗎的呢]|"
                 r"^(?:a |an |the |not |fine$|happy$|tired$|sorry$|from |going|hungry|looking)", value, re.I):
        return ""
    if re.match(r"^(?:我是|我係|i am|i['’]m)", text, re.I) and re.search(
            r"學生|老師|工程師|醫生|爸爸|媽媽|人$|[a-z]+ [a-z]+", value, re.I):
        return ""
    return value


def friend_name(text):
    match = FRIEND.search(text)
    if not match:
        return ""
    value = match[1].strip()
    if re.search(r"誰|邊個|什麼|甚麼|咩|新聞|中文|英文|朋友", value):
        return ""
    return value


def acknowledgment(answer):
    """Confirmations that the model copies into later turns if they are recalled."""
    return bool(LOOP_REPLY.search(answer) or NAME_ACK.search(answer))


def terms(text):
    """Chinese bigrams plus Latin words for SQLite FTS5 without a tokenizer extension."""
    words = []
    for part in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.lower()):
        if part.isascii():
            if part not in {"the", "my", "your", "for", "what", "did", "you", "is", "was", "i", "a"}:
                words.append(part)
        else:
            words.extend(part[i:i+2] for i in range(len(part)-1))
    return " ".join(words)


class Memory:
    def __init__(self, directory=None, key=None):
        path = ":memory:"
        if directory and isinstance(key, str) and re.fullmatch("[a-f0-9]{64}", key):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            path = directory / (hashlib.sha256(key.encode()).hexdigest() + ".sqlite")
            path.touch(mode=0o600, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=.25)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS prefs (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE VIRTUAL TABLE IF NOT EXISTS turns USING fts5(
                tokens, question UNINDEXED, answer UNINDEXED
            );
        """)

    def get(self, key):
        row = self.db.execute("SELECT value FROM prefs WHERE key=?", (key,)).fetchone()
        return row[0] if row else ""

    def set(self, key, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO prefs VALUES (?,?)", (key, value))

    def save(self, question, answer):
        with self.db:
            self.db.execute("INSERT INTO turns VALUES (?,?,?)",
                            (terms(question + " " + answer), question, answer))
            self.db.execute("DELETE FROM turns WHERE rowid <= (SELECT max(rowid)-500 FROM turns)")

    def recent(self, limit=2):
        return self.db.execute("SELECT question,answer FROM turns ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()

    def friends(self):
        try:
            data = json.loads(self.get("friends") or "[]")
        except json.JSONDecodeError:
            return []
        return [name for name in data if isinstance(name, str)][:8]

    def remember_friend(self, name):
        names = [item for item in self.friends() if item != name]
        names.append(name)
        self.set("friends", json.dumps(names[-8:], ensure_ascii=False))

    def recall(self, query):
        tokens = list(dict.fromkeys(terms(query).split()))[:24]
        asking = bool(WHO.search(query) or ASK_FRIEND.search(query) or introduction(query) or friend_name(query))

        def keep(row):
            return not ASKS_NAME.search(row[1]) and (asking or not acknowledgment(row[1]))

        rows = [row for row in self.recent(8) if keep(row)][:2]
        if tokens:
            matches = self.db.execute(
                "SELECT question,answer FROM turns WHERE tokens MATCH ? ORDER BY rank, rowid DESC LIMIT 4",
                (" OR ".join(f'"{word}"' for word in tokens),))
            rows += [row for row in matches if row not in rows and keep(row)][:2]
        return [{"user": q[:80], "reply": a[:100]} for q, a in rows]

    def quick(self, text, lang):
        def line(zh, yue, en, nan):
            return {"zh": zh, "yue": yue, "en": en, "nan": nan}[lang]

        if FORGET.fullmatch(text.strip(" 。！!.")):
            self.wipe()
            return line("已清除你的對話和名字。", "清咗你嘅對話同名喇。", "I've cleared your name and conversation history.",
                        "你的對話佮名我清掉矣。")
        if ASK_FRIEND.search(text):
            names = self.friends()
            if not names:
                return line("我還沒記下你朋友的名字。", "我仲未記低你朋友個名。", "I don't have your friend's name yet.",
                            "我猶未記你朋友的名。")
            joined = "、".join(names)
            return line(f"你的朋友是{joined}。", f"你朋友係{joined}。", f"Your friend is {joined}.",
                        f"你的朋友是{joined}。")
        friend = friend_name(text)
        if friend:
            self.remember_friend(friend)
            rest = text[FRIEND.search(text).end():].strip(" ，,。.!！、")
            if not QUESTION.search(rest):
                return line(f"好，你的朋友叫{friend}。", f"記住喇，你朋友叫{friend}。", f"Got it, your friend is {friend}.",
                            f"好，你的朋友叫{friend}。")
        name = introduction(text)
        if name:
            self.set("name", name)
            rest = text[NAME.match(text).end():].strip(" ，,。.!！、")
            if not QUESTION.search(rest):
                return line(f"好，我記住了，你叫{name}。", f"記住喇，你叫{name}。", f"Got it, I'll remember you as {name}.",
                            f"好，我記矣，你叫{name}。")
        if WHO.search(text):
            name = self.get("name")
            if name:
                return line(f"你是{name}啊。", f"你係{name}呀。", f"You're {name}.", f"你是{name}。")
            return line("我還沒記下你的名字。", "我仲未記低你個名。", "I don't have your name yet.",
                        "我猶未記你的名。")
        if RECAP.search(text):
            for question, _ in self.recent(10):
                if not RECAP.search(question) and not WHO.search(question):
                    q = question[:65].rstrip("。？?!！.")
                    return line(f"剛才你說的是，{q}。", f"頭先你講緊，{q}。", f"You were saying, {q}.",
                                f"頭先你講的是，{q}。")
            return line("目前還沒有上一段對話。", "暫時未有之前嘅對話。", "I don't have an earlier conversation yet.",
                        "這馬猶未有頭前的對話。")
        return ""

    def wipe(self):
        """Drop the saved name, notes and conversation. The next call starts blank."""
        with self.db:
            self.db.execute("DELETE FROM prefs")
            self.db.execute("DELETE FROM turns")

    def close(self):
        self.db.close()
