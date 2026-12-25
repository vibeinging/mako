package makocore

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func openTestChatStore(t *testing.T) *ChatStore {
	t.Helper()
	c, e := OpenChatStore(t.TempDir())
	if e != nil {
		t.Fatalf("OpenChatStore: %v", e)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func TestChatStoreLifecycle(t *testing.T) {
	c := openTestChatStore(t)
	conv, e := c.CreateChat("ollama/local/test")
	if e != nil {
		t.Fatalf("CreateChat: %v", e)
	}
	if conv.Title != "新对话" || conv.ID == "" {
		t.Fatalf("unexpected conversation: %+v", conv)
	}
	if _, e = c.AppendMessage(conv.ID, "user", json.RawMessage(`"帮我把这段文字翻成英文：你好世界"`), ""); e != nil {
		t.Fatalf("AppendMessage user: %v", e)
	}
	if _, e = c.AppendMessage(conv.ID, "assistant", json.RawMessage(`"Hello world."`), "thinking…"); e != nil {
		t.Fatalf("AppendMessage assistant: %v", e)
	}
	chats, e := c.ListChats()
	if e != nil || len(chats) != 1 {
		t.Fatalf("ListChats: %v %d", e, len(chats))
	}
	if chats[0].Title != "帮我把这段文字翻成英文：你好世界" {
		t.Fatalf("title not derived from first user message: %q", chats[0].Title)
	}
	msgs, e := c.ChatMessages(conv.ID)
	if e != nil || len(msgs) != 2 {
		t.Fatalf("ChatMessages: %v %d", e, len(msgs))
	}
	if msgs[0].Role != "user" || msgs[1].Role != "assistant" || msgs[1].Reasoning != "thinking…" {
		t.Fatalf("unexpected messages: %+v %+v", msgs[0], msgs[1])
	}
	var text string
	if json.Unmarshal(msgs[0].Content, &text) != nil || text != "帮我把这段文字翻成英文：你好世界" {
		t.Fatalf("content round trip broken: %s", msgs[0].Content)
	}
	if e = c.DeleteChat(conv.ID); e != nil {
		t.Fatalf("DeleteChat: %v", e)
	}
	if e = c.DeleteChat(conv.ID); e == nil {
		t.Fatal("deleting twice should fail")
	}
	if _, e = c.ChatMessages(conv.ID); e == nil {
		t.Fatal("messages of deleted chat should be gone")
	}
}

func TestChatStoreReopenPersists(t *testing.T) {
	dir := t.TempDir()
	c, e := OpenChatStore(dir)
	if e != nil {
		t.Fatalf("open: %v", e)
	}
	conv, e := c.CreateChat("alias-a")
	if e != nil {
		t.Fatalf("CreateChat: %v", e)
	}
	if _, e = c.AppendMessage(conv.ID, "user", json.RawMessage(`"第一句"`), ""); e != nil {
		t.Fatalf("AppendMessage: %v", e)
	}
	c.Close()
	reopened, e := OpenChatStore(dir)
	if e != nil {
		t.Fatalf("reopen: %v", e)
	}
	defer reopened.Close()
	msgs, e := reopened.ChatMessages(conv.ID)
	if e != nil || len(msgs) != 1 {
		t.Fatalf("history lost after reopen: %v %d", e, len(msgs))
	}
	chats, _ := reopened.ListChats()
	if len(chats) != 1 || chats[0].Title != "第一句" {
		t.Fatalf("conversation lost after reopen: %+v", chats)
	}
}

func TestChatStoreMultimodalRoundTrip(t *testing.T) {
	c := openTestChatStore(t)
	conv, _ := c.CreateChat("alias-b")
	parts := json.RawMessage(`[{"type":"text","text":"这张图里有什么？"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="}}]`)
	if _, e := c.AppendMessage(conv.ID, "user", parts, ""); e != nil {
		t.Fatalf("AppendMessage: %v", e)
	}
	msgs, e := c.ChatMessages(conv.ID)
	if e != nil || len(msgs) != 1 {
		t.Fatalf("ChatMessages: %v %d", e, len(msgs))
	}
	var back []map[string]any
	if json.Unmarshal(msgs[0].Content, &back) != nil || len(back) != 2 {
		t.Fatalf("parts round trip broken: %s", msgs[0].Content)
	}
	if back[0]["type"] != "text" || back[1]["type"] != "image_url" {
		t.Fatalf("parts order/types changed: %v", back)
	}
	if contentText(msgs[0].Content) != "这张图里有什么？" {
		t.Fatalf("contentText should read text parts: %q", contentText(msgs[0].Content))
	}
}

func TestChatStoreTitleTruncationAndOrder(t *testing.T) {
	c := openTestChatStore(t)
	long := ""
	for i := 0; i < 10; i++ {
		long += "一二三四五六七八九十"
	}
	first, _ := c.CreateChat("a")
	second, _ := c.CreateChat("b")
	if _, e := c.AppendMessage(first.ID, "user", json.RawMessage(`"`+long+`"`), ""); e != nil {
		t.Fatalf("AppendMessage: %v", e)
	}
	chats, _ := c.ListChats()
	if len(chats) != 2 {
		t.Fatalf("expected 2 chats, got %d", len(chats))
	}
	runes := []rune(chats[0].Title)
	if chats[0].ID != first.ID || len(runes) != 31 || runes[30] != '…' {
		t.Fatalf("title truncation or ordering wrong: %q %+v", chats[0].Title, chats[0])
	}
	if chats[1].ID != second.ID || chats[1].Title != "新对话" {
		t.Fatalf("untouched chat changed: %+v", chats[1])
	}
}

func TestChatStoreFilePermissions(t *testing.T) {
	dir := t.TempDir()
	c, e := OpenChatStore(dir)
	if e != nil {
		t.Fatalf("open: %v", e)
	}
	defer c.Close()
	info, e := os.Stat(filepath.Join(dir, "chats.db"))
	if e != nil {
		t.Fatalf("stat: %v", e)
	}
	if info.Mode().Perm() != 0600 {
		t.Fatalf("chats.db should be 0600, got %v", info.Mode().Perm())
	}
}

func TestChatStoreUpdateAndRetry(t *testing.T) {
	c := openTestChatStore(t)
	conv, e := c.CreateChat("alias-1")
	if e != nil {
		t.Fatal(e)
	}
	title := "  自定义标题  "
	alias := "alias-2"
	updated, e := c.UpdateChat(conv.ID, &title, &alias)
	if e != nil || updated.Title != "自定义标题" || updated.ModelAlias != "alias-2" {
		t.Fatalf("UpdateChat failed: %v %+v", e, updated)
	}
	if _, e = c.UpdateChat("missing", &title, nil); e == nil {
		t.Fatal("updating missing conversation should fail")
	}
	if _, e = c.AppendMessage(conv.ID, "user", json.RawMessage(`"hello"`), ""); e != nil {
		t.Fatal(e)
	}
	// retry when last turn is user must not duplicate user turn
	if e = c.PrepareRetry(conv.ID, "alias-2", json.RawMessage(`"hello"`), false); e != nil {
		t.Fatal(e)
	}
	msgs, _ := c.ChatMessages(conv.ID)
	if len(msgs) != 1 || msgs[0].Role != "user" {
		t.Fatalf("retry duplicated user turn: %+v", msgs)
	}
	// append assistant reply then regenerate should drop trailing assistant only
	if _, e = c.AppendMessage(conv.ID, "assistant", json.RawMessage(`"old reply"`), "old think"); e != nil {
		t.Fatal(e)
	}
	if e = c.PrepareRetry(conv.ID, "alias-2", json.RawMessage(`"hello"`), true); e != nil {
		t.Fatal(e)
	}
	msgs, _ = c.ChatMessages(conv.ID)
	if len(msgs) != 1 || msgs[0].Role != "user" {
		t.Fatalf("regenerate should leave only user turn: %+v", msgs)
	}
}
