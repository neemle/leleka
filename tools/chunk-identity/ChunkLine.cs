namespace Leleka.Tools.ChunkIdentity;

/// One PREFILL-R line: the aggregate hash of a prefill chunk and the hashes of its first and last row.
internal sealed record ChunkLine(int Request, int First, int Rows, string Fnv, string FirstRow, string LastRow);