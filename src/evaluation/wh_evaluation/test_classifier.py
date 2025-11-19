"""
Tests for WH question classification functionality.
"""

import pytest
from .classifier import classify_question, normalize_text, WH_PATTERNS


class TestNormalizeText:
    """Tests for the normalize_text function."""

    def test_normalize_empty_string(self):
        """Test normalization of empty string."""
        assert normalize_text("") == ""

    def test_normalize_none(self):
        """Test normalization of None."""
        assert normalize_text(None) == ""

    def test_normalize_lowercase(self):
        """Test conversion to lowercase."""
        assert normalize_text("QUEM É O AUTOR?") == "quem é o autor?"

    def test_normalize_extra_spaces(self):
        """Test removal of extra spaces."""
        assert normalize_text("Quem   é    o autor?") == "quem é o autor?"

    def test_normalize_leading_trailing_spaces(self):
        """Test removal of leading and trailing spaces."""
        assert normalize_text("  Quem é o autor?  ") == "quem é o autor?"

    def test_normalize_mixed(self):
        """Test normalization with mixed issues."""
        assert normalize_text("  QUEM   É    O AUTOR?  ") == "quem é o autor?"


class TestClassifyQuestion:
    """Tests for the classify_question function."""

    # Tests for 'quem' (who)
    def test_quem_basic(self):
        """Test basic 'quem' question."""
        assert classify_question("Quem é o autor?") == "WH"

    def test_quem_uppercase(self):
        """Test 'quem' with uppercase."""
        assert classify_question("QUEM É O AUTOR?") == "WH"

    def test_quem_with_spaces(self):
        """Test 'quem' with extra spaces."""
        assert classify_question("  Quem   é o autor?  ") == "WH"

    def test_quem_not_at_start(self):
        """Test 'quem' not at the start should be 'other'."""
        assert classify_question("Você sabe quem é o autor?") == "other"

    # Tests for 'o que' and 'que' (what)
    def test_o_que(self):
        """Test 'o que' question."""
        assert classify_question("O que aconteceu?") == "WH"

    def test_que_alone(self):
        """Test 'que' alone at start."""
        assert classify_question("Que horas são?") == "WH"

    def test_o_que_uppercase(self):
        """Test 'o que' with uppercase."""
        assert classify_question("O QUE ACONTECEU?") == "WH"

    # Tests for 'qual' and 'quais' (which)
    def test_qual(self):
        """Test 'qual' question."""
        assert classify_question("Qual é o nome?") == "WH"

    def test_quais(self):
        """Test 'quais' question."""
        assert classify_question("Quais são as opções?") == "WH"

    # Tests for 'quando' (when)
    def test_quando(self):
        """Test 'quando' question."""
        assert classify_question("Quando isso aconteceu?") == "WH"

    def test_quando_uppercase(self):
        """Test 'quando' with uppercase."""
        assert classify_question("QUANDO ISSO ACONTECEU?") == "WH"

    # Tests for 'onde' (where)
    def test_onde(self):
        """Test 'onde' question."""
        assert classify_question("Onde ele mora?") == "WH"

    def test_onde_uppercase(self):
        """Test 'onde' with uppercase."""
        assert classify_question("ONDE ELE MORA?") == "WH"

    # Tests for 'por que', 'por quê', 'porque' (why)
    def test_por_que(self):
        """Test 'por que' question."""
        assert classify_question("Por que você fez isso?") == "WH"

    def test_por_que_accent(self):
        """Test 'por quê' with accent."""
        assert classify_question("Por quê?") == "WH"

    def test_porque(self):
        """Test 'porque' at start."""
        assert classify_question("Porque ele não veio?") == "WH"

    # Tests for 'como' (how)
    def test_como(self):
        """Test 'como' question."""
        assert classify_question("Como você fez isso?") == "WH"

    def test_como_uppercase(self):
        """Test 'como' with uppercase."""
        assert classify_question("COMO VOCÊ FEZ ISSO?") == "WH"

    # Tests for 'quanto', 'quanta', 'quantos', 'quantas' (how much/many)
    def test_quanto(self):
        """Test 'quanto' question."""
        assert classify_question("Quanto custa?") == "WH"

    def test_quanta(self):
        """Test 'quanta' question."""
        assert classify_question("Quanta água você precisa?") == "WH"

    def test_quantos(self):
        """Test 'quantos' question."""
        assert classify_question("Quantos livros você tem?") == "WH"

    def test_quantas(self):
        """Test 'quantas' question."""
        assert classify_question("Quantas pessoas vieram?") == "WH"

    # Tests for non-WH questions (should return 'other')
    def test_yes_no_question(self):
        """Test yes/no question."""
        assert classify_question("É verdade que ele veio?") == "other"

    def test_statement(self):
        """Test statement (not a question)."""
        assert classify_question("Ele veio ontem.") == "other"

    def test_embedded_wh_word(self):
        """Test question with WH-word not at start."""
        assert classify_question("Você sabe quando ele vem?") == "other"

    def test_word_containing_wh(self):
        """Test word containing WH pattern but not a WH word."""
        # 'Queremos' contains 'que' but shouldn't match
        assert classify_question("Queremos saber a verdade?") == "other"

    def test_empty_string(self):
        """Test empty string."""
        assert classify_question("") == "other"

    def test_none_input(self):
        """Test None input."""
        assert classify_question(None) == "other"

    def test_whitespace_only(self):
        """Test whitespace-only string."""
        assert classify_question("   ") == "other"

    # Edge cases
    def test_wh_word_only(self):
        """Test question with only WH word."""
        assert classify_question("Quem?") == "WH"

    def test_multiple_wh_words(self):
        """Test question starting with WH word (regardless of other WH words)."""
        assert classify_question("Quando e onde aconteceu?") == "WH"

    def test_punctuation_after_wh(self):
        """Test WH word followed by punctuation."""
        assert classify_question("Quem, afinal, é o autor?") == "WH"

    def test_special_characters(self):
        """Test question with special characters."""
        assert classify_question("Quem é o \"autor\"?") == "WH"

    # Word boundary tests
    def test_word_boundary_quem(self):
        """Test that word boundary works correctly for 'quem'."""
        assert classify_question("Quem é?") == "WH"
        # Word starting with 'quem' but not 'quem' alone shouldn't match at word level
        # However, the current regex uses \b which should handle this

    def test_case_insensitive(self):
        """Test case insensitivity across different WH words."""
        questions = [
            "quem é?", "QUEM é?", "Quem É?",
            "onde mora?", "ONDE MORA?", "Onde Mora?",
            "como funciona?", "COMO FUNCIONA?", "Como Funciona?"
        ]
        for q in questions:
            assert classify_question(q) == "WH"


class TestWHPatterns:
    """Tests to verify WH_PATTERNS are correctly defined."""

    def test_patterns_have_start_anchor(self):
        """Verify all patterns use ^ to match start of string."""
        for pattern in WH_PATTERNS:
            assert pattern.startswith('^'), f"Pattern {pattern} should start with ^"

    def test_patterns_have_word_boundary(self):
        """Verify all patterns use word boundary."""
        for pattern in WH_PATTERNS:
            assert r'\b' in pattern, f"Pattern {pattern} should contain word boundary"

    def test_pattern_count(self):
        """Verify we have all expected WH patterns."""
        # 8 patterns: quem, o que/que, qual/quais, quando, onde, por que variants, como, quanto variants
        assert len(WH_PATTERNS) == 8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
