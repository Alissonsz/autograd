package tokenizer

import (
	"strings"
	"unicode"
)

type Tokenizer struct {
	tokens       map[string]int
	tokensLookup map[int]string
	rules        []MergeRule
}

type MergeRule struct {
	left  string
	right string
}

type RuleSnapshot struct {
	Left  string `json:"left"`
	Right string `json:"right"`
}

type Snapshot struct {
	Tokens       map[string]int `json:"tokens"`
	TokensLookup map[int]string `json:"tokens_lookup"`
	Rules        []RuleSnapshot `json:"rules"`
}

func NewTokenizer() Tokenizer {
	return Tokenizer{
		tokens:       make(map[string]int),
		tokensLookup: make(map[int]string),
		rules:        make([]MergeRule, 0),
	}
}

func splitPiece(piece string) []string {
	runes := []rune(piece)
	if len(runes) == 0 {
		return nil
	}
	isWord := true
	for _, r := range runes {
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			isWord = false
			break
		}
	}
	if !isWord {
		return []string{piece}
	}
	out := make([]string, 0, len(runes))
	out = append(out, "<w>"+string(runes[0]))
	for _, r := range runes[1:] {
		out = append(out, string(r))
	}
	return out
}

func preTokenize(text string) []string {
	cur := make([]rune, 0)
	out := make([]string, 0)

	flush := func() {
		if len(cur) > 0 {
			out = append(out, string(cur))
			cur = make([]rune, 0)
		}
	}

	for _, c := range text {
		switch {
		case unicode.IsLetter(c) || unicode.IsDigit(c):
			cur = append(cur, c)
		case unicode.IsSpace(c):
			flush()
			out = append(out, " ")
		default:
			flush()
			out = append(out, string(c))
		}
	}

	flush()
	return out
}

func (t *Tokenizer) ParseSentence(text string, iterCount int) {
	preTokenized := preTokenize(text)

	splittedWords := make([][]string, 0)
	for _, w := range preTokenized {
		// piece := splitPiece(w)
		piece := strings.Split(w, "")
		splittedWords = append(splittedWords, piece)

		for _, c := range piece {
			if _, ok := t.tokens[c]; !ok {
				t.tokens[c] = len(t.tokensLookup)
				t.tokensLookup[len(t.tokensLookup)] = c
			}
		}
	}

	for range iterCount {
		freqs := make(map[MergeRule]int)
		for _, w := range splittedWords {

			for i := range len(w) - 1 {
				left, right := w[i], w[i+1]
				rule := MergeRule{left: left, right: right}
				_, ok := freqs[rule]
				if !ok {
					freqs[rule] = 0
				}
				freqs[rule]++
			}
		}

		var highRule MergeRule
		higherFreq := 0

		for k, v := range freqs {
			if v > higherFreq {
				higherFreq = v
				highRule = k
			}
		}

		highRuleStr := highRule.left + highRule.right
		t.tokens[highRuleStr] = len(t.tokensLookup)
		t.tokensLookup[len(t.tokensLookup)] = highRuleStr
		t.rules = append(t.rules, highRule)

		for wIdx, w := range splittedWords {
			initialLen := len(w)
			newSplit := make([]string, 0)

			for i := 0; i < initialLen-1; i++ {
				left, right := w[i], w[i+1]
				rule := MergeRule{left: left, right: right}

				if rule == highRule {
					newSplit = append(newSplit, left+right)
					i++
				} else {
					newSplit = append(newSplit, left)

					if i == initialLen-2 {
						newSplit = append(newSplit, right)
					}
				}
			}
			splittedWords[wIdx] = newSplit
		}

	}
}

func (t *Tokenizer) AddToken(text string) {
	t.tokens[text] = len(t.tokensLookup)
	t.tokensLookup[len(t.tokensLookup)] = text
}

func (t *Tokenizer) Lookup(text string) int {
	return t.tokens[text]
}

func (t *Tokenizer) IdToToken(id int) string {
	return t.tokensLookup[id]
}

func (t *Tokenizer) Vocabulary() map[string]int {
	return t.tokens
}

func (t *Tokenizer) Encode(text string) []int {
	var tokens []int

	preTokenized := preTokenize(text)

	splittedWords := make([][]string, 0)
	for _, w := range preTokenized {
		splittedWords = append(splittedWords, strings.Split(w, ""))
	}

	for wIdx, splitWord := range splittedWords {
		for _, r := range t.rules {

			newSplit := make([]string, 0)

			for i := 0; i < len(splitWord); i++ {
				if i < len(splitWord)-1 {
					left, right := splitWord[i], splitWord[i+1]
					if (MergeRule{left: left, right: right}) == r {
						newSplit = append(newSplit, left+right)
						i++
						continue
					}
				}
				newSplit = append(newSplit, splitWord[i])
			}
			splitWord = newSplit

		}
		splittedWords[wIdx] = splitWord
	}

	for _, s := range splittedWords {
		for _, w := range s {

			tokens = append(tokens, t.tokens[w])
		}
	}

	return tokens
}

func (t *Tokenizer) Decode(IDs []int) []string {
	var words []string

	for _, id := range IDs {
		words = append(words, t.tokensLookup[id])
	}

	return words
}

func (t Tokenizer) Snapshot() Snapshot {
	tokens := make(map[string]int, len(t.tokens))
	for k, v := range t.tokens {
		tokens[k] = v
	}

	tokensLookup := make(map[int]string, len(t.tokensLookup))
	for k, v := range t.tokensLookup {
		tokensLookup[k] = v
	}

	rules := make([]RuleSnapshot, 0, len(t.rules))
	for _, rule := range t.rules {
		rules = append(rules, RuleSnapshot{Left: rule.left, Right: rule.right})
	}

	return Snapshot{
		Tokens:       tokens,
		TokensLookup: tokensLookup,
		Rules:        rules,
	}
}

func NewFromSnapshot(snapshot Snapshot) Tokenizer {
	tokens := make(map[string]int, len(snapshot.Tokens))
	for k, v := range snapshot.Tokens {
		tokens[k] = v
	}

	tokensLookup := make(map[int]string, len(snapshot.TokensLookup))
	for k, v := range snapshot.TokensLookup {
		tokensLookup[k] = v
	}

	rules := make([]MergeRule, 0, len(snapshot.Rules))
	for _, rule := range snapshot.Rules {
		rules = append(rules, MergeRule{left: rule.Left, right: rule.Right})
	}

	return Tokenizer{
		tokens:       tokens,
		tokensLookup: tokensLookup,
		rules:        rules,
	}
}
