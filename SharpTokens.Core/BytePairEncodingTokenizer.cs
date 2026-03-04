using System.Text;
using System.Text.RegularExpressions;

namespace SharpTokens.Core;

/// <summary>
/// A Byte Pair Encoding tokenizer that uses GPT-4's regex pattern to split text
/// into chunks before learning/applying merges. This prevents merges from crossing
/// word boundaries, avoiding wasteful tokens like "dog.", "dog!", "dog@" as separate entries.
///
/// Usage:
///   var tokenizer = new BpeTokenizer();
///   tokenizer.Train("training corpus here...", vocabSize: 300);
///   int[] tokens = tokenizer.Encode("text to encode");
///   string decoded = tokenizer.Decode(tokens);
/// </summary>
public partial class BytePairEncodingTokenizer
{
    /// <summary>
    /// GPT-4 split pattern adapted for .NET.
    /// Possessive quantifiers (?+, ++) are not supported in .NET,
    /// so they are converted to atomic groups (?>...).
    ///
    /// The pattern splits text into meaningful chunks:
    ///   - Contractions: 's, 't, 'd, 'm, 'll, 've, 're
    ///   - Words: optional leading punctuation + letters
    ///   - Numbers: up to 3 digits at a time
    ///   - Punctuation: non-letter/non-number sequences + optional trailing newlines
    ///   - Newlines: whitespace-prefixed newlines
    ///   - Trailing whitespace: spaces not followed by non-whitespace
    ///   - Other whitespace
    /// </summary>
    private const string Gpt4SplitPattern =
        @"'(?i:[sdmt]|ll|ve|re)|(?>[^\r\n\p{L}\p{N}]?)\p{L}+|\p{N}{1,3}| ?(?>[^\s\p{L}\p{N}]+)[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";

    [GeneratedRegex(Gpt4SplitPattern)]
    private static partial Regex SplitRegex();

    /// <summary>
    /// Ordered list of learned merge rules. Each entry maps a pair of token IDs
    /// to the new token ID that replaces them. The order matters — during encoding,
    /// merges are applied in the same sequence they were learned during training.
    /// </summary>
    public List<((int First, int Second) Pair, int NewId)> Merges { get; private set; } = new();

    /// <summary>
    /// Maps each token ID to its byte representation.
    /// IDs 0-255 map to single bytes. IDs 256+ map to concatenated byte sequences
    /// built up through merge operations.
    /// </summary>
    public Dictionary<int, byte[]> Vocab { get; private set; } = new();

    /// <summary>
    /// Whether the tokenizer has been trained and is ready to encode/decode.
    /// </summary>
    public bool IsTrained => Merges.Count > 0 || Vocab.Count > 0;

    /// <summary>
    /// Trains the tokenizer by learning BPE merge rules from the given text.
    /// Text is first split into chunks using the GPT-4 regex pattern, then
    /// BPE merges are learned across all chunks without crossing chunk boundaries.
    /// </summary>
    /// <param name="text">The training corpus to learn vocabulary from</param>
    /// <param name="vocabSize">Target vocabulary size (must be >= 256)</param>
    /// <param name="verbose">If true, logs each merge operation to the console</param>
    /// <exception cref="ArgumentException">Thrown when vocabSize is less than 256</exception>
    public void Train(string text, int vocabSize, bool verbose = false)
    {
        const int baseVocabSize = 256;

        if (vocabSize < baseVocabSize)
            throw new ArgumentException("Vocabulary size must be >= 256.", nameof(vocabSize));

        // Reset state from any previous training
        Merges = new List<((int, int), int)>();
        Vocab = new Dictionary<int, byte[]>();

        // Initialize base vocabulary: each byte value maps to itself
        for (var i = 0; i < baseVocabSize; i++)
            Vocab[i] = new[] { (byte)i };

        if (string.IsNullOrWhiteSpace(text))
            return;

        // Split text into chunks using GPT-4 pattern, convert each to byte token lists.
        // Each chunk is processed independently — merges never cross chunk boundaries.
        var chunks = SplitIntoChunks(text);

        var numberOfMerges = vocabSize - baseVocabSize;
        var nextId = baseVocabSize;

        for (var i = 0; i < numberOfMerges; i++)
        {
            // Count pair frequencies across ALL chunks
            var stats = new Dictionary<(int, int), int>();
            foreach (var chunk in chunks)
            {
                GetPairFrequencies(chunk, stats);
            }

            if (stats.Count == 0)
                break;

            var bestPair = stats.MaxBy(x => x.Value).Key;
            var newId = nextId++;

            // Apply the merge within each chunk independently
            for (var c = 0; c < chunks.Count; c++)
            {
                chunks[c] = MergePair(chunks[c], bestPair, newId);
            }

            Merges.Add((bestPair, newId));
            Vocab[newId] = Vocab[bestPair.Item1].Concat(Vocab[bestPair.Item2]).ToArray();

            if (verbose)
            {
                var byteRepr = Encoding.UTF8.GetString(Vocab[newId]);
                Console.WriteLine(
                    $"Merge {i + 1}/{numberOfMerges}: " +
                    $"({bestPair.Item1}, {bestPair.Item2}) -> {newId} " +
                    $"(\"{byteRepr}\") [frequency: {stats[bestPair]}]");
            }
        }
    }

    /// <summary>
    /// Encodes text into token IDs using the learned merge rules.
    /// Text is first split using the GPT-4 regex pattern, then each chunk
    /// is independently encoded by replaying merges in training order.
    /// </summary>
    /// <param name="text">The text to encode</param>
    /// <returns>Array of token IDs</returns>
    /// <exception cref="InvalidOperationException">Thrown when the tokenizer has not been trained</exception>
    public int[] Encode(string text)
    {
        if (!IsTrained)
            throw new InvalidOperationException(
                "Tokenizer has not been trained. Call Train() first.");

        if (string.IsNullOrEmpty(text))
            return Array.Empty<int>();

        var chunks = SplitIntoChunks(text);
        var result = new List<int>();

        foreach (var chunk in chunks)
        {
            var tokens = chunk;

            // Replay each merge rule in training order within this chunk
            foreach (var (pair, newId) in Merges)
            {
                tokens = MergePair(tokens, pair, newId);
            }

            result.AddRange(tokens);
        }

        return result.ToArray();
    }

    /// <summary>
    /// Decodes token IDs back to the original text using the learned vocabulary.
    /// </summary>
    /// <param name="ids">Array of token IDs to decode</param>
    /// <returns>The decoded UTF-8 string</returns>
    /// <exception cref="InvalidOperationException">Thrown when the tokenizer has not been trained</exception>
    /// <exception cref="ArgumentException">Thrown when an unknown token ID is encountered</exception>
    public string Decode(int[] ids)
    {
        if (!IsTrained)
            throw new InvalidOperationException(
                "Tokenizer has not been trained. Call Train() first.");

        var bytes = new List<byte>();

        foreach (var id in ids)
        {
            if (!Vocab.TryGetValue(id, out var tokenBytes))
                throw new ArgumentException(
                    $"Token ID {id} not found in vocabulary.", nameof(ids));

            bytes.AddRange(tokenBytes);
        }

        return Encoding.UTF8.GetString(bytes.ToArray());
    }

    /// <summary>
    /// Splits text into chunks using the GPT-4 regex pattern,
    /// then converts each chunk into an array of UTF-8 byte token IDs.
    /// </summary>
    private List<int[]> SplitIntoChunks(string text)
    {
        var matches = SplitRegex().Matches(text);
        var chunks = new List<int[]>(matches.Count);

        foreach (Match match in matches)
        {
            chunks.Add(
                Encoding.UTF8.GetBytes(match.Value)
                    .Select(b => (int)b)
                    .ToArray());
        }

        return chunks;
    }

    /// <summary>
    /// Counts the frequency of all adjacent token pairs in the sequence.
    /// Accumulates into an existing dictionary when provided.
    /// </summary>
    public Dictionary<(int, int), int> GetPairFrequencies(int[] ids,
        Dictionary<(int, int), int>? counts = null)
    {
        var currCounts = counts ?? new Dictionary<(int, int), int>();

        for (var i = 0; i < ids.Length - 1; i++)
        {
            var pair = (ids[i], ids[i + 1]);
            currCounts.TryAdd(pair, 0);
            currCounts[pair]++;
        }

        return currCounts;
    }

    /// <summary>
    /// Replaces all non-overlapping occurrences of a token pair with a new token ID.
    /// </summary>
    public int[] MergePair(int[] ids, (int First, int Second) pair, int newId)
    {
        var result = new List<int>();

        for (var i = 0; i < ids.Length; i++)
        {
            if (ids[i] == pair.First && i < ids.Length - 1 && ids[i + 1] == pair.Second)
            {
                result.Add(newId);
                i++;
            }
            else
            {
                result.Add(ids[i]);
            }
        }

        return result.ToArray();
    }
}