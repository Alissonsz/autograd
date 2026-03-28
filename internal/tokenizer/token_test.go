package tokenizer

import (
	"fmt"
	"strings"
	"testing"
)

var tokenizer = NewTokenizer()

func TestParse(t *testing.T) {
	tokenizer.ParseSentence(strings.ToLower("harry was seen driving a car while drinking wizard's beer."), 15)
	fmt.Println(tokenizer.tokens)
}

func TestEncode(t *testing.T) {
	fmt.Println(tokenizer.Encode("you were driving"))
}

func TestPreTokenize(t *testing.T) {
	fmt.Println(preTokenize("harry said."))
}
