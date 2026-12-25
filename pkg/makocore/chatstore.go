package makocore

import (
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	_ "github.com/mattn/go-sqlite3"
)

// Chat history lives in chats.db next to config.json; message content keeps the
// exact JSON the model saw (plain string or OpenAI content-parts array) so a
// conversation can be replayed upstream without loss.
type Conversation struct {
	ID         string `json:"id"`
	Title      string `json:"title"`
	ModelAlias string `json:"model_alias"`
	CreatedAt  int64  `json:"created_at"`
	UpdatedAt  int64  `json:"updated_at"`
}
type ChatMessage struct {
	ID             string          `json:"id"`
	ConversationID string          `json:"conversation_id"`
	Role           string          `json:"role"`
	Content        json.RawMessage `json:"content"`
	Reasoning      string          `json:"reasoning,omitempty"`
	CreatedAt      int64           `json:"created_at"`
}

type ChatStore struct {
	mu     sync.Mutex
	db     *sql.DB
	lastMs int64 // strictly increasing, so ordering never degrades within one millisecond
}

const chatDefaultTitle = "新对话"

func (c *ChatStore) now() int64 {
	ms := time.Now().UnixMilli()
	if ms <= c.lastMs {
		ms = c.lastMs + 1
	}
	c.lastMs = ms
	return ms
}

func OpenChatStore(dir string) (*ChatStore, error) {
	if e := os.MkdirAll(dir, 0700); e != nil {
		return nil, e
	}
	path := filepath.Join(dir, "chats.db")
	file, e := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0600)
	if e != nil {
		return nil, e
	}
	file.Close()
	if e = os.Chmod(path, 0600); e != nil {
		return nil, e
	}
	db, e := sql.Open("sqlite3", "file:"+path+"?_journal_mode=WAL&_busy_timeout=5000&_foreign_keys=on")
	if e != nil {
		return nil, e
	}
	// One connection serializes writes and keeps SQLITE_BUSY out of the UI path.
	db.SetMaxOpenConns(1)
	if _, e = db.Exec(`CREATE TABLE IF NOT EXISTS conversations(
	id TEXT PRIMARY KEY,
	title TEXT NOT NULL DEFAULT '',
	model_alias TEXT NOT NULL DEFAULT '',
	created_at INTEGER NOT NULL,
	updated_at INTEGER NOT NULL
)`); e != nil {
		db.Close()
		return nil, fmt.Errorf("聊天数据库无法初始化：%w", e)
	}
	if _, e = db.Exec(`CREATE TABLE IF NOT EXISTS messages(
	id TEXT PRIMARY KEY,
	conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
	role TEXT NOT NULL,
	content TEXT NOT NULL,
	reasoning TEXT NOT NULL DEFAULT '',
	created_at INTEGER NOT NULL
)`); e != nil {
		db.Close()
		return nil, fmt.Errorf("聊天数据库无法初始化：%w", e)
	}
	if _, e = db.Exec(`CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id, created_at)`); e != nil {
		db.Close()
		return nil, fmt.Errorf("聊天数据库无法初始化：%w", e)
	}
	return &ChatStore{db: db}, nil
}
func (c *ChatStore) Close() error { return c.db.Close() }

func (c *ChatStore) ListChats() ([]Conversation, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	rows, e := c.db.Query(`SELECT id, title, model_alias, created_at, updated_at FROM conversations ORDER BY updated_at DESC, id LIMIT 200`)
	if e != nil {
		return nil, e
	}
	defer rows.Close()
	out := []Conversation{}
	for rows.Next() {
		var v Conversation
		if e = rows.Scan(&v.ID, &v.Title, &v.ModelAlias, &v.CreatedAt, &v.UpdatedAt); e != nil {
			return nil, e
		}
		out = append(out, v)
	}
	return out, rows.Err()
}
func (c *ChatStore) CreateChat(alias string) (Conversation, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	now := c.now()
	v := Conversation{ID: ID(), Title: chatDefaultTitle, ModelAlias: alias, CreatedAt: now, UpdatedAt: now}
	if _, e := c.db.Exec(`INSERT INTO conversations(id, title, model_alias, created_at, updated_at) VALUES(?,?,?,?,?)`, v.ID, v.Title, v.ModelAlias, v.CreatedAt, v.UpdatedAt); e != nil {
		return Conversation{}, e
	}
	return v, nil
}
func (c *ChatStore) DeleteChat(id string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	res, e := c.db.Exec(`DELETE FROM conversations WHERE id = ?`, id)
	if e != nil {
		return e
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return errors.New("会话不存在")
	}
	return nil
}
func (c *ChatStore) ChatMessages(id string) ([]ChatMessage, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	var exists int
	if e := c.db.QueryRow(`SELECT EXISTS(SELECT 1 FROM conversations WHERE id = ?)`, id).Scan(&exists); e != nil || exists == 0 {
		return nil, errors.New("会话不存在")
	}
	rows, e := c.db.Query(`SELECT id, conversation_id, role, content, reasoning, created_at FROM messages WHERE conversation_id = ? ORDER BY created_at, id LIMIT 1000`, id)
	if e != nil {
		return nil, e
	}
	defer rows.Close()
	out := []ChatMessage{}
	for rows.Next() {
		var v ChatMessage
		var content string
		if e = rows.Scan(&v.ID, &v.ConversationID, &v.Role, &content, &v.Reasoning, &v.CreatedAt); e != nil {
			return nil, e
		}
		v.Content = json.RawMessage(content)
		out = append(out, v)
	}
	return out, rows.Err()
}
func (c *ChatStore) TouchChat(id, alias string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	res, e := c.db.Exec(`UPDATE conversations SET model_alias = ?, updated_at = ? WHERE id = ?`, alias, c.now(), id)
	if e != nil {
		return e
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return errors.New("会话不存在")
	}
	return nil
}
func (c *ChatStore) UpdateChat(id string, title, alias *string) (Conversation, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	var v Conversation
	if e := c.db.QueryRow(`SELECT id, title, model_alias, created_at, updated_at FROM conversations WHERE id = ?`, id).Scan(&v.ID, &v.Title, &v.ModelAlias, &v.CreatedAt, &v.UpdatedAt); e != nil {
		if errors.Is(e, sql.ErrNoRows) {
			return Conversation{}, errors.New("会话不存在")
		}
		return Conversation{}, e
	}
	if title != nil {
		trimmed := strings.TrimSpace(*title)
		if trimmed != "" {
			v.Title = truncateRunes(trimmed, 80)
		}
	}
	if alias != nil {
		v.ModelAlias = *alias
	}
	if _, e := c.db.Exec(`UPDATE conversations SET title = ?, model_alias = ? WHERE id = ?`, v.Title, v.ModelAlias, v.ID); e != nil {
		return Conversation{}, e
	}
	return v, nil
}
func (c *ChatStore) PrepareRetry(conversationID, alias string, userContent json.RawMessage, regenerate bool) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	var exists int
	if e := c.db.QueryRow(`SELECT EXISTS(SELECT 1 FROM conversations WHERE id = ?)`, conversationID).Scan(&exists); e != nil || exists == 0 {
		return errors.New("会话不存在")
	}
	tx, e := c.db.Begin()
	if e != nil {
		return e
	}
	defer tx.Rollback()
	var lastID, lastRole string
	err := tx.QueryRow(`SELECT id, role FROM messages WHERE conversation_id = ? ORDER BY created_at DESC, id DESC LIMIT 1`, conversationID).Scan(&lastID, &lastRole)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return err
	}
	if regenerate && err == nil && lastRole == "assistant" {
		if _, e = tx.Exec(`DELETE FROM messages WHERE id = ?`, lastID); e != nil {
			return e
		}
		lastID, lastRole = "", ""
		err = tx.QueryRow(`SELECT id, role FROM messages WHERE conversation_id = ? ORDER BY created_at DESC, id DESC LIMIT 1`, conversationID).Scan(&lastID, &lastRole)
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
	}
	now := c.now()
	if err == nil && lastRole == "user" {
		if _, e = tx.Exec(`UPDATE conversations SET model_alias = ?, updated_at = ? WHERE id = ?`, alias, now, conversationID); e != nil {
			return e
		}
	} else {
		if _, e = tx.Exec(`INSERT INTO messages(id, conversation_id, role, content, reasoning, created_at) VALUES(?,?,?,?,?,?)`, ID(), conversationID, "user", string(userContent), "", now); e != nil {
			return e
		}
		var current string
		title := ""
		if e = tx.QueryRow(`SELECT title FROM conversations WHERE id = ?`, conversationID).Scan(&current); e == nil && (current == chatDefaultTitle || current == "") {
			title = chatTitleFrom(userContent)
		}
		if title != "" {
			_, e = tx.Exec(`UPDATE conversations SET title = ?, model_alias = ?, updated_at = ? WHERE id = ?`, title, alias, now, conversationID)
		} else {
			_, e = tx.Exec(`UPDATE conversations SET model_alias = ?, updated_at = ? WHERE id = ?`, alias, now, conversationID)
		}
		if e != nil {
			return e
		}
	}
	return tx.Commit()
}
func (c *ChatStore) AppendMessage(conversationID, role string, content json.RawMessage, reasoning string) (ChatMessage, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	var exists int
	if e := c.db.QueryRow(`SELECT EXISTS(SELECT 1 FROM conversations WHERE id = ?)`, conversationID).Scan(&exists); e != nil || exists == 0 {
		return ChatMessage{}, errors.New("会话不存在")
	}
	now := c.now()
	v := ChatMessage{ID: ID(), ConversationID: conversationID, Role: role, Content: content, Reasoning: reasoning, CreatedAt: now}
	tx, e := c.db.Begin()
	if e != nil {
		return ChatMessage{}, e
	}
	defer tx.Rollback()
	if _, e = tx.Exec(`INSERT INTO messages(id, conversation_id, role, content, reasoning, created_at) VALUES(?,?,?,?,?,?)`, v.ID, v.ConversationID, v.Role, string(v.Content), v.Reasoning, v.CreatedAt); e != nil {
		return ChatMessage{}, e
	}
	title := ""
	if role == "user" {
		var current string
		if e = tx.QueryRow(`SELECT title FROM conversations WHERE id = ?`, conversationID).Scan(&current); e == nil && (current == chatDefaultTitle || current == "") {
			title = chatTitleFrom(content)
		}
	}
	if title != "" {
		_, e = tx.Exec(`UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?`, title, now, conversationID)
	} else {
		_, e = tx.Exec(`UPDATE conversations SET updated_at = ? WHERE id = ?`, now, conversationID)
	}
	if e != nil {
		return ChatMessage{}, e
	}
	if e = tx.Commit(); e != nil {
		return ChatMessage{}, e
	}
	return v, nil
}

func chatTitleFrom(content json.RawMessage) string {
	runes := []rune(strings.TrimSpace(contentText(content)))
	if len(runes) == 0 {
		return ""
	}
	if len(runes) > 30 {
		return string(runes[:30]) + "…"
	}
	return string(runes)
}
func contentText(content json.RawMessage) string {
	var text string
	if json.Unmarshal(content, &text) == nil {
		return text
	}
	var parts []map[string]json.RawMessage
	if json.Unmarshal(content, &parts) == nil {
		var b strings.Builder
		for _, p := range parts {
			var kind string
			json.Unmarshal(p["type"], &kind)
			if kind != "text" {
				continue
			}
			var piece string
			if json.Unmarshal(p["text"], &piece) == nil {
				b.WriteString(piece)
			}
		}
		return b.String()
	}
	return ""
}
func ensureUTF8(s string) string {
	if utf8.ValidString(s) {
		return s
	}
	return strings.ToValidUTF8(s, "")
}
