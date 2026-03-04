using System.Text;
using AutoFixture;
using SharpTokens.Core;

namespace SharpTokens.Tests;

[TestFixture]
public class BytePairEncodingTokenizerTests
{
    private BytePairEncodingTokenizer _tokenizer;
    private Fixture _fixture;

    private const string TestText = """Ｕｎｉｃｏｄｅ! 🅤🅝🅘🅒🅞🅓🅔‽ 🇺‌🇳‌🇮‌🇨‌🇴‌🇩‌🇪! 😄 The very name strikes fear and awe into the hearts of programmers worldwide. We all know we ought to "support Unicode" in our software (whatever that means—like using wchar_t for all the strings, right?). But Unicode can be abstruse, and diving into the thousand-page Unicode Standard plus its dozens of supplementary annexes, reports, and notes can be more than a little intimidating. I don't blame programmers for still finding the whole thing mysterious, even 30 years after Unicode's inception.""";

    [SetUp]
    public void SetUp()
    {
        _tokenizer = new BytePairEncodingTokenizer();
        _fixture = new Fixture();
    }

    #region Train - Parameter Validation

    [Test]
    public void Train_VocabSizeLessThan256_ThrowsArgumentException()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            _tokenizer.Train("test", 255));

        Assert.That(ex!.ParamName, Is.EqualTo("vocabSize"));
        Assert.That(ex.Message, Does.Contain("Vocabulary size must be >= 256"));
    }

    [Test]
    public void Train_VocabSizeEquals256_DoesNotThrow()
    {
        Assert.DoesNotThrow(() =>
            _tokenizer.Train("test", 256));
    }

    [Test]
    public void Train_NullText_ProducesBaseVocabOnly()
    {
        _tokenizer.Train(null!, 300);

        Assert.That(_tokenizer.Merges, Is.Empty);
        Assert.That(_tokenizer.Vocab, Has.Count.EqualTo(256));
    }

    [Test]
    public void Train_EmptyString_ProducesBaseVocabOnly()
    {
        _tokenizer.Train(string.Empty, 300);

        Assert.That(_tokenizer.Merges, Is.Empty);
        Assert.That(_tokenizer.Vocab, Has.Count.EqualTo(256));
    }

    [Test]
    public void Train_WhitespaceOnly_ProducesBaseVocabOnly()
    {
        _tokenizer.Train("   \t\n  ", 300);

        Assert.That(_tokenizer.Merges, Is.Empty);
    }

    #endregion

    #region Train - Vocabulary Building

    [Test]
    public void Train_BaseVocab_Contains256ByteEntries()
    {
        _tokenizer.Train("hello", 256);

        Assert.That(_tokenizer.Vocab, Has.Count.EqualTo(256));

        for (var i = 0; i < 256; i++)
        {
            Assert.That(_tokenizer.Vocab[i], Is.EqualTo(new[] { (byte)i }));
        }
    }

    [Test]
    public void Train_WithMerges_VocabGrowsBeyond256()
    {
        _tokenizer.Train("aaaa aaaa aaaa", 258);

        Assert.That(_tokenizer.Vocab.Count, Is.EqualTo(258));
        Assert.That(_tokenizer.Vocab.ContainsKey(256), Is.True);
        Assert.That(_tokenizer.Vocab.ContainsKey(257), Is.True);
    }

    [Test]
    public void Train_ExcessiveVocabSize_StopsWhenNoPairsLeft()
    {
        _tokenizer.Train("hi hi hi", 10000);

        // Limited input means limited merges possible
        Assert.That(_tokenizer.Merges.Count, Is.LessThan(10000 - 256));
    }

    [Test]
    public void Train_MergedVocabEntries_AreCorrectByteSequences()
    {
        // "abab abab abab" — the pair (97,98)='ab' should be most frequent
        _tokenizer.Train("abab abab abab", 257);

        Assert.That(_tokenizer.Vocab[256], Is.EqualTo(new byte[] { 97, 98 }));
    }

    [Test]
    public void Train_ResetsOnSubsequentCall()
    {
        _tokenizer.Train("hello hello hello hello", 300);
        var firstMergeCount = _tokenizer.Merges.Count;

        _tokenizer.Train("b", 256);

        Assert.That(_tokenizer.Merges, Is.Empty);
        Assert.That(firstMergeCount, Is.GreaterThan(0));
    }

    #endregion

    #region Train - Regex Split Behavior

    [Test]
    public void Train_DoesNotMergeAcrossWordBoundaries()
    {
        // "dog. dog! dog@" — without regex split, BPE could merge "g" with "." or "!" etc.
        // With regex split, "dog" is one chunk, punctuation is another.
        // So the merge for ('d','o') or ('o','g') should exist but not ('g','.')
        _tokenizer.Train("dog. dog! dog@ dog. dog! dog@", 260);

        var mergedBytes = _tokenizer.Merges
            .Select(m => _tokenizer.Vocab[m.NewId])
            .Select(bytes => Encoding.UTF8.GetString(bytes))
            .ToList();

        // "dog" substrings can merge, but "g." "g!" "g@" should never appear
        Assert.That(mergedBytes, Does.Not.Contain("g."));
        Assert.That(mergedBytes, Does.Not.Contain("g!"));
        Assert.That(mergedBytes, Does.Not.Contain("g@"));
    }

    [Test]
    public void Train_Contractions_SplitCorrectly()
    {
        // "don't" should split into "don" + "'t"
        // So merges within "don" are fine, but 'n' and apostrophe should not merge
        _tokenizer.Train("don't won't can't don't won't can't", 265);

        var mergedBytes = _tokenizer.Merges
            .Select(m => _tokenizer.Vocab[m.NewId])
            .Select(bytes => Encoding.UTF8.GetString(bytes))
            .ToList();

        Assert.That(mergedBytes, Does.Not.Contain("n'"));
    }

    [Test]
    public void Train_NumbersSplitInGroupsOfThree()
    {
        // "123456" should split into "123" and "456"
        // So digits within a group merge, but '3' and '4' should not merge
        _tokenizer.Train("123456 123456 123456 123456", 262);

        var mergedBytes = _tokenizer.Merges
            .Select(m => _tokenizer.Vocab[m.NewId])
            .Select(bytes => Encoding.UTF8.GetString(bytes))
            .ToList();

        Assert.That(mergedBytes, Does.Not.Contain("34"));
    }

    [Test]
    public void Train_WordsShareMergesRegardlessOfPunctuation()
    {
        // The whole point: "dog" in "dog.", "dog!", "dog " should all benefit
        // from the same merge rules, not create separate tokens.
        var text = "The dog. A dog! My dog? The dog. A dog! My dog?";
        _tokenizer.Train(text, 260);

        // Encode different punctuation contexts — "dog" portion should use same tokens
        var dogPeriod = _tokenizer.Encode("dog.");
        var dogBang = _tokenizer.Encode("dog!");
        var dogQuestion = _tokenizer.Encode("dog?");

        // The first N tokens (the "dog" part) should be identical across all three
        // The last token(s) will differ (the punctuation)
        var dogPartPeriod = dogPeriod.Take(dogPeriod.Length - 1).ToArray();
        var dogPartBang = dogBang.Take(dogBang.Length - 1).ToArray();
        var dogPartQuestion = dogQuestion.Take(dogQuestion.Length - 1).ToArray();

        Assert.That(dogPartBang, Is.EqualTo(dogPartPeriod));
        Assert.That(dogPartQuestion, Is.EqualTo(dogPartPeriod));
    }

    [Test]
    public void Train_LeadingSpaceGroupedWithWord()
    {
        // The regex pattern groups a leading space with the following word:
        // " hello" is one chunk. This is standard GPT-4 behavior.
        var text = "hello world hello world hello world";
        _tokenizer.Train(text, 270);

        var mergedBytes = _tokenizer.Merges
            .Select(m => _tokenizer.Vocab[m.NewId])
            .Select(bytes => Encoding.UTF8.GetString(bytes))
            .ToList();

        // " world" or substrings like " w" can form as merges
        // but "o " (end of hello + space) should NOT merge since they're in different chunks
        Assert.That(mergedBytes, Does.Not.Contain("o "));
    }

    #endregion

    #region Encode - Before Training

    [Test]
    public void Encode_BeforeTraining_ThrowsInvalidOperationException()
    {
        var tokenizer = new BytePairEncodingTokenizer();

        Assert.Throws<InvalidOperationException>(() =>
            tokenizer.Encode("hello"));
    }

    #endregion

    #region Encode - Basic Behavior

    [Test]
    public void Encode_EmptyString_ReturnsEmptyArray()
    {
        _tokenizer.Train("training data", 300);

        var result = _tokenizer.Encode(string.Empty);

        Assert.That(result, Is.Empty);
    }

    [Test]
    public void Encode_NoMerges_ReturnsRawBytes()
    {
        _tokenizer.Train("hello", 256);

        var result = _tokenizer.Encode("hello");
        var expected = Encoding.UTF8.GetBytes("hello").Select(b => (int)b).ToArray();

        Assert.That(result, Is.EqualTo(expected));
    }

    [Test]
    public void Encode_SingleAsciiChar_ReturnsAsciiValue()
    {
        _tokenizer.Train("A", 256);

        var result = _tokenizer.Encode("A");

        Assert.That(result, Is.EqualTo(new[] { 65 }));
    }

    [Test]
    public void Encode_TrainingText_CompressesEffectively()
    {
        var text = "hello world hello world hello world";
        _tokenizer.Train(text, 300);

        var result = _tokenizer.Encode(text);
        var originalByteCount = Encoding.UTF8.GetBytes(text).Length;

        Assert.That(result.Length, Is.LessThan(originalByteCount));
    }

    #endregion

    #region Encode - New Text (Not Training Data)

    [Test]
    public void Encode_NewTextWithLearnedPatterns_AppliesMerges()
    {
        _tokenizer.Train("hello hello hello", 270);

        var result = _tokenizer.Encode("hello");
        var rawByteCount = Encoding.UTF8.GetBytes("hello").Length;

        Assert.That(result.Length, Is.LessThanOrEqualTo(rawByteCount));
    }

    [Test]
    public void Encode_TextWithUnknownPatterns_FallsBackToRawBytes()
    {
        _tokenizer.Train("aaaaaa aaaaaa", 260);

        var result = _tokenizer.Encode("xyz");

        Assert.That(result, Is.Not.Empty);
        Assert.That(result, Is.EqualTo(new[] { 120, 121, 122 }));
    }

    #endregion

    #region Encode - Token ID Validity

    [Test]
    public void Encode_NoMerges_AllTokensInByteRange()
    {
        _tokenizer.Train("test", 256);

        var result = _tokenizer.Encode("test string");

        Assert.That(result, Is.All.InRange(0, 255));
    }

    [Test]
    public void Encode_WithMerges_MergedTokensStartAt256()
    {
        _tokenizer.Train("aaaa aaaa aaaa", 260);

        var result = _tokenizer.Encode("aaaa aaaa");
        var mergedTokens = result.Where(t => t >= 256).ToArray();

        Assert.That(mergedTokens, Is.Not.Empty);
        Assert.That(mergedTokens, Is.All.GreaterThanOrEqualTo(256));
    }

    [Test]
    public void Encode_MaxTokenId_DoesNotExceedVocabSize()
    {
        var vocabSize = 300;
        _tokenizer.Train(TestText, vocabSize);

        var result = _tokenizer.Encode(TestText);

        Assert.That(result.Max(), Is.LessThan(vocabSize));
    }

    #endregion

    #region Decode - Before Training

    [Test]
    public void Decode_BeforeTraining_ThrowsInvalidOperationException()
    {
        var tokenizer = new BytePairEncodingTokenizer();

        Assert.Throws<InvalidOperationException>(() =>
            tokenizer.Decode(new[] { 65 }));
    }

    #endregion

    #region Decode - Basic Behavior

    [Test]
    public void Decode_EmptyArray_ReturnsEmptyString()
    {
        _tokenizer.Train("hello", 300);

        var result = _tokenizer.Decode(Array.Empty<int>());

        Assert.That(result, Is.EqualTo(string.Empty));
    }

    [Test]
    public void Decode_RawByteTokens_ReturnsCorrectText()
    {
        _tokenizer.Train("hello", 256);

        var result = _tokenizer.Decode(new[] { 104, 105 });

        Assert.That(result, Is.EqualTo("hi"));
    }

    [Test]
    public void Decode_UnknownTokenId_ThrowsArgumentException()
    {
        _tokenizer.Train("hello", 260);

        Assert.Throws<ArgumentException>(() =>
            _tokenizer.Decode(new[] { 65, 99999 }));
    }

    #endregion

    #region Round-Trip: Encode -> Decode

    [Test]
    public void RoundTrip_SimpleAscii()
    {
        var text = "hello world";
        _tokenizer.Train(text, 300);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(text)), Is.EqualTo(text));
    }

    [Test]
    public void RoundTrip_NoMerges()
    {
        var text = "hello";
        _tokenizer.Train(text, 256);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(text)), Is.EqualTo(text));
    }

    [Test]
    public void RoundTrip_RepeatedWords()
    {
        var text = "hello hello hello hello hello";
        _tokenizer.Train(text, 300);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(text)), Is.EqualTo(text));
    }

    [Test]
    public void RoundTrip_Emoji()
    {
        var text = "😄😄😄";
        _tokenizer.Train(text, 270);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(text)), Is.EqualTo(text));
    }

    [Test]
    public void RoundTrip_MixedAsciiAndUnicode()
    {
        var text = "Hello 世界 World";
        _tokenizer.Train(text, 280);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(text)), Is.EqualTo(text));
    }

    [Test]
    public void RoundTrip_ComplexUnicodeTestText()
    {
        _tokenizer.Train(TestText, 400);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(TestText)), Is.EqualTo(TestText));
    }

    [Test]
    public void RoundTrip_Contractions()
    {
        var text = "I don't think they'll believe we've done it";
        _tokenizer.Train(text, 280);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(text)), Is.EqualTo(text));
    }

    [Test]
    public void RoundTrip_NumbersAndPunctuation()
    {
        var text = "The price is $123,456.78 — not $999!";
        _tokenizer.Train(text, 280);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(text)), Is.EqualTo(text));
    }

    [Test]
    public void RoundTrip_Newlines()
    {
        var text = "line one\nline two\r\nline three\n\nline five";
        _tokenizer.Train(text, 280);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(text)), Is.EqualTo(text));
    }

    [TestCase(256)]
    [TestCase(257)]
    [TestCase(300)]
    [TestCase(400)]
    [TestCase(512)]
    public void RoundTrip_VariousVocabSizes(int vocabSize)
    {
        var text = "the quick brown fox jumps over the lazy dog";
        _tokenizer.Train(text, vocabSize);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(text)), Is.EqualTo(text));
    }

    #endregion

    #region Round-Trip: New Text (Not in Training Data)

    [Test]
    public void RoundTrip_NewTextSharingPatterns()
    {
        _tokenizer.Train("hello world hello world hello", 300);

        var newText = "hello there world";

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(newText)), Is.EqualTo(newText));
    }

    [Test]
    public void RoundTrip_CompletelyNewText()
    {
        _tokenizer.Train("aaaa bbbb cccc", 270);

        var newText = "xyz 123";

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(newText)), Is.EqualTo(newText));
    }

    #endregion

    #region Determinism

    [Test]
    public void Train_SameInput_ProducesSameMerges()
    {
        var tokenizer2 = new BytePairEncodingTokenizer();

        _tokenizer.Train(TestText, 350);
        tokenizer2.Train(TestText, 350);

        Assert.That(_tokenizer.Merges, Is.EqualTo(tokenizer2.Merges));
    }

    [Test]
    public void Encode_SameInput_ProducesSameResult()
    {
        _tokenizer.Train("deterministic test data is important", 280);

        var result1 = _tokenizer.Encode("deterministic");
        var result2 = _tokenizer.Encode("deterministic");

        Assert.That(result1, Is.EqualTo(result2));
    }

    #endregion

    #region Vocabulary Size Impact

    [Test]
    public void Encode_HigherVocabSize_ShorterOrEqualOutput()
    {
        var trainingText = string.Join(" ", Enumerable.Repeat("hello world", 20));

        var low = new BytePairEncodingTokenizer();
        var high = new BytePairEncodingTokenizer();
        low.Train(trainingText, 280);
        high.Train(trainingText, 360);

        var resultLow = low.Encode(trainingText);
        var resultHigh = high.Encode(trainingText);

        Assert.That(resultHigh.Length, Is.LessThanOrEqualTo(resultLow.Length));
    }

    [Test]
    public void Encode_IncreasingVocabSize_MonotonicallyDecreasingLength()
    {
        var text = string.Join(" ", Enumerable.Repeat("hello world", 20));

        var t280 = new BytePairEncodingTokenizer();
        var t320 = new BytePairEncodingTokenizer();
        var t360 = new BytePairEncodingTokenizer();
        t280.Train(text, 280);
        t320.Train(text, 320);
        t360.Train(text, 360);

        var r280 = t280.Encode(text);
        var r320 = t320.Encode(text);
        var r360 = t360.Encode(text);

        Assert.That(r320.Length, Is.LessThanOrEqualTo(r280.Length));
        Assert.That(r360.Length, Is.LessThanOrEqualTo(r320.Length));
    }

    #endregion

    #region Random Data

    [Test]
    public void RoundTrip_RandomText()
    {
        var text = string.Join(" ", _fixture.CreateMany<string>(10));
        _tokenizer.Train(text, 350);

        Assert.That(_tokenizer.Decode(_tokenizer.Encode(text)), Is.EqualTo(text));
    }

    [Test]
    public void Encode_LongRepeatedText_CompressesEffectively()
    {
        var text = string.Join(" ", Enumerable.Repeat("test", 100));
        _tokenizer.Train(text, 400);

        var result = _tokenizer.Encode(text);
        var originalByteCount = Encoding.UTF8.GetBytes(text).Length;

        Assert.That(result.Length, Is.LessThan(originalByteCount));
    }

    #endregion
}