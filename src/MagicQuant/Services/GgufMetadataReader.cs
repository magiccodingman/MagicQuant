using System.Text.Json;
using MagicQuant.Helpers;
using MQ.DB;

namespace MagicQuant.Services;

internal sealed class GgufMetadataReader
{
    private readonly PythonManager _python;
    private DirectorySnapshot? _directorySnapshot;

    private sealed record DirectorySnapshot(string Path, string Stamp, string Options, string Json);

    public GgufMetadataReader(PythonManager python)
    {
        _python = python ?? throw new ArgumentNullException(nameof(python));
    }

    public async Task<GgufTensorReadResult> ReadAsync(
        string ggufPath,
        string workingDirectory,
        CancellationToken ct = default,
        IReadOnlyCollection<string>? freezeFormats = null,
        IReadOnlyCollection<string>? protectedNames = null,
        bool fingerprintProtectedPayloads = true,
        IReadOnlyCollection<string>? freezeTensorNames = null,
        bool fingerprintMetadata = false,
        bool readProtectedOptions = false,
        bool reuseUnchangedDirectory = false)
    {
        using var trace = MagicQuant.Runtime.PipelineTrace.Begin("gguf.read-metadata");
        if (string.IsNullOrWhiteSpace(ggufPath) || !File.Exists(ggufPath))
            throw new FileNotFoundException("GGUF metadata source was not found.", ggufPath);

        string? stamp = null;
        string? options = null;
        if (reuseUnchangedDirectory && !fingerprintProtectedPayloads && Config.Current.QualifiedRehearsal == null)
        {
            stamp = await BenchmarkEvidenceService.ReadLinuxFileStampAsync(ggufPath, ct);
            if (stamp != null)
            {
                options = JsonSerializer.Serialize(new { freezeFormats, freezeTensorNames, protectedNames,
                    fingerprintMetadata, readProtectedOptions, Config.Current.Source.FastTokenizerDirectory });
                var cached = Volatile.Read(ref _directorySnapshot);
                if (cached != null && cached.Path == ggufPath && cached.Stamp == stamp && cached.Options == options)
                {
                    trace?.SetOutcome(new { cacheHit = true });
                    return ParseAndValidate(cached.Json, ggufPath);
                }
            }
        }

        Directory.CreateDirectory(workingDirectory);

        string unique = Guid.NewGuid().ToString("N");
        string payloadPath = Path.Combine(workingDirectory, $"read_gguf_tensors_{unique}.json");
        string resultPath = Path.Combine(workingDirectory, $"read_gguf_tensors_result_{unique}.json");
        string scriptPath = Path.Combine(workingDirectory, $"read_gguf_tensors_{unique}.py");

        try
        {
            await File.WriteAllTextAsync(
                payloadPath,
                JsonSerializer.Serialize(new
                {
                    gguf_path = ggufPath,
                    output_path = resultPath,
                    freeze_formats = freezeFormats,
                    freeze_tensor_names = freezeTensorNames,
                    protected_names = protectedNames,
                    fingerprint_payloads = fingerprintProtectedPayloads,
                    fingerprint_metadata = fingerprintMetadata,
                    read_protected_options = readProtectedOptions,
                    profile_metadata = trace != null,
                    fast_tokenizer_directory = Config.Current.Source.FastTokenizerDirectory,
                    maximum_hash_read_mib_per_second = Config.Current.QualifiedRehearsal?.MaximumHashReadMibPerSecond,
                    direct_payload_reads = Config.Current.QualifiedRehearsal?.UseDirectAuthoritativeHashReads == true,
                    source_fingerprint_directory = Config.Current.QualifiedRehearsal?.RetainAuthoritativeDigest == true &&
                        Config.Current.Source.GgufPath is string sourcePath && Cache.OutputDirectory is string outputDirectory &&
                        Path.GetFullPath(sourcePath) == Path.GetFullPath(ggufPath)
                            ? Path.Combine(outputDirectory, "authoritative-tensor-digests") : null
                }),
                ct);

            const string py = """
                              import hashlib
                              import json
                              import mmap
                              import os
                              import sys
                              import tempfile
                              import time

                              payload_path = sys.argv[1]
                              with open(payload_path, "r", encoding="utf-8") as f:
                                  payload = json.load(f)

                              output_path = payload["output_path"]

                              def fingerprint_direct(path, offset, size, rate):
                                  alignment = 4096
                                  block_size = 1024**2
                                  start = offset - offset % alignment
                                  end = offset + size
                                  digest = hashlib.sha256()
                                  fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                                  try:
                                      with mmap.mmap(-1, block_size) as buffer:
                                          with memoryview(buffer) as view:
                                              for position in range(start, end, block_size):
                                                  first = max(offset - position, 0)
                                                  last = min(end - position, block_size)
                                                  length = (last + alignment - 1) // alignment * alignment
                                                  started = time.monotonic()
                                                  count = os.preadv(fd, [view[:length]], position)
                                                  if count < last:
                                                      raise IOError("Short direct read while verifying protected tensor")
                                                  digest.update(view[first:last])
                                                  time.sleep(max(0.0, count / rate - (time.monotonic() - started)))
                                  finally:
                                      os.close(fd)
                                  return digest.hexdigest()

                              def file_stamp(path):
                                  stat = os.stat(path)
                                  return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]

                              def fingerprint_source(path, tensor, rate, directory, stamp):
                                  path = os.path.abspath(path)
                                  offset, size = int(tensor.data_offset), int(tensor.n_bytes)
                                  if file_stamp(path) != stamp:
                                      raise IOError("Authoritative GGUF changed after reading tensor metadata")
                                  identity = [path, stamp, tensor.name, tensor.tensor_type.name,
                                              [int(dimension) for dimension in tensor.shape], offset, size]
                                  key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
                                  receipt = os.path.join(directory, key + ".sha256")
                                  try:
                                      with open(receipt, "r", encoding="ascii") as f:
                                          saved = f.read(65)
                                      if len(saved) == 64 and all(c in "0123456789abcdef" for c in saved):
                                          if file_stamp(path) == stamp:
                                              return saved
                                  except (OSError, UnicodeError):
                                      pass

                                  digest = fingerprint_direct(path, offset, size, rate)
                                  if file_stamp(path) != stamp:
                                      raise IOError("Authoritative GGUF changed while verifying protected tensor")
                                  os.makedirs(directory, exist_ok=True)
                                  temporary = tempfile.NamedTemporaryFile(mode="w", encoding="ascii", dir=directory,
                                                                          delete=False)
                                  try:
                                      with temporary:
                                          temporary.write(digest)
                                      os.replace(temporary.name, receipt)
                                  finally:
                                      if os.path.exists(temporary.name):
                                          os.unlink(temporary.name)
                                  return digest

                              def fingerprint(tensor, rate_mib):
                                  if payload["direct_payload_reads"] and tensor.n_bytes >= 1024**3:
                                      if directory := payload["source_fingerprint_directory"]:
                                          return fingerprint_source(payload["gguf_path"], tensor, rate_mib * 1024**2,
                                                                    directory, source_stamp)
                                      return fingerprint_direct(payload["gguf_path"], int(tensor.data_offset),
                                                                int(tensor.n_bytes), rate_mib * 1024**2)
                                  view = memoryview(tensor.data).cast("B")
                                  if rate_mib is None or len(view) < 1024**3:
                                      return hashlib.sha256(view).hexdigest()
                                  rate = rate_mib * 1024**2
                                  digest = hashlib.sha256()
                                  for offset in range(0, len(view), 1024**2):
                                      block = view[offset:offset + 1024**2]
                                      started = time.monotonic()
                                      digest.update(block)
                                      time.sleep(max(0.0, len(block) / rate - (time.monotonic() - started)))
                                  return digest.hexdigest()

                              def resolve_type_name(t):
                                  for attr in ["type_name", "tensor_type", "type"]:
                                      v = getattr(t, attr, None)
                                      if v is None:
                                          continue
                                      if hasattr(v, "name"):
                                          return str(v.name)
                                      return str(v)
                                  return "UNKNOWN"

                              stages = {}
                              stage_start = time.monotonic()

                              def finish_stage(name):
                                  global stage_start
                                  now = time.monotonic()
                                  stages[name] = now - stage_start
                                  stage_start = now

                              def read_directory(gguf, path, accelerated):
                                  if not accelerated:
                                      return gguf.GGUFReader(path)
                                  import struct
                                  try:
                                      from gguf.gguf_reader import GGUFReader, GGUFValueType, ReaderField
                                  except ImportError:
                                      return gguf.GGUFReader(path)
                                  GGUF_MAX_ARRAY_ELEMENTS = GGUF_MAX_STRING_LENGTH = 1024**3

                                  class TokenizerDirectoryReader(GGUFReader):
                                      optimized_keys = {
                                          "tokenizer.ggml.tokens", "tokenizer.ggml.scores",
                                          "tokenizer.ggml.token_type", "tokenizer.ggml.merges",
                                      }

                                      def _build_fields(self, offs, count):
                                          endian = "<" if self.endianess.name == "LITTLE" else ">"
                                          read_n = struct.Struct(endian + "Q").unpack_from
                                          for _ in range(count):
                                              start = offs
                                              klen, kdata = self._get_str(offs)
                                              offs += int(klen.nbytes + kdata.nbytes)
                                              key = bytes(kdata).decode("utf-8")
                                              if "\0" in key:
                                                  raise ValueError("Metadata key contains NUL")
                                              raw_type = self._get(offs, self.gguf_scalar_to_np[GGUFValueType.UINT32])
                                              offs += int(raw_type.nbytes)
                                              parts = [klen, kdata, raw_type]
                                              if key in self.optimized_keys and int(raw_type[0]) == GGUFValueType.ARRAY:
                                                  array_type, length = struct.unpack_from(endian + "IQ", self.data, offs)
                                                  if length > GGUF_MAX_ARRAY_ELEMENTS:
                                                      raise ValueError("Invalid tokenizer array length")
                                                  physical = memoryview(self.data)
                                                  parts.extend((physical[offs:offs+4], physical[offs+4:offs+12]))
                                                  offs += 12
                                                  scalar = self.gguf_scalar_to_np.get(array_type)
                                                  if array_type == GGUFValueType.STRING:
                                                      for _ in range(length):
                                                          size, = read_n(self.data, offs)
                                                          parts.append(physical[offs:offs+8])
                                                          parts.append(physical[offs+8:offs+8+size])
                                                          offs += 8 + size
                                                          if size > GGUF_MAX_STRING_LENGTH or offs > self.data.nbytes:
                                                              raise ValueError("Invalid tokenizer string extent")
                                                  elif scalar is not None:
                                                      width = scalar().dtype.itemsize
                                                      end = offs + length * width
                                                      if end > self.data.nbytes:
                                                          raise ValueError("Invalid tokenizer scalar extent")
                                                      parts.extend(physical[pos:pos+width] for pos in range(offs,end,width))
                                                      offs = end
                                                  else:
                                                      raise NotImplementedError("Tokenizer array uses the ordinary metadata parser")
                                                  self._push_field(ReaderField(start, key, parts, [], [GGUFValueType.ARRAY]), skip_sum=True)
                                                  continue
                                              n, field_parts, indices, types = self._get_field_parts(offs, raw_type[0])
                                              self._push_field(ReaderField(start, key, parts + field_parts,
                                                                               [3 + i for i in indices], types), skip_sum=True)
                                              offs += n
                                          return offs

                                  try:
                                      return TokenizerDirectoryReader(path)
                                  except (AttributeError, TypeError, NotImplementedError):
                                      return gguf.GGUFReader(path)

                              try:
                                  import gguf
                                  finish_stage("import_seconds")
                                  source_stamp = (file_stamp(payload["gguf_path"])
                                                  if payload["source_fingerprint_directory"] else None)
                                  accelerated = payload.get("fast_tokenizer_directory", False)
                                  initial_stamp = file_stamp(payload["gguf_path"]) if accelerated else None
                                  reader = read_directory(gguf, payload["gguf_path"], accelerated)
                                  finish_stage("directory_seconds")
                                  tensor_names = [t.name for t in reader.tensors]
                                  tensor_types = {t.name: resolve_type_name(t) for t in reader.tensors}

                                  formats = set(payload.get("freeze_formats") or [])
                                  unknown_formats = formats - set(gguf.GGMLQuantizationType.__members__)
                                  if unknown_formats:
                                      raise ValueError(f"Unknown freeze formats: {sorted(unknown_formats)}")
                                  frozen_names = set(payload.get("freeze_tensor_names") or [])
                                  unknown_names = frozen_names - tensor_types.keys()
                                  if unknown_names:
                                      raise ValueError(f"Unknown exact freeze tensor names: {sorted(unknown_names, key=str)}")
                                  selected = set(payload.get("protected_names") or [])
                                  for name, scheme in tensor_types.items():
                                      if scheme not in formats and name not in frozen_names:
                                          continue
                                      selected.add(name)
                                      prefix = name.removesuffix(".weight")
                                      selected.update(
                                          dep for suffix in (".scale", ".input_scale")
                                          if (dep := prefix + suffix) in tensor_types
                                      )
                                  fingerprint_payloads = payload["fingerprint_payloads"]
                                  fingerprints = {}
                                  for t in reader.tensors:
                                      if t.name in selected:
                                          fingerprints[t.name] = {
                                              "Scheme": tensor_types[t.name],
                                              "Shape": ",".join(map(str, t.shape)),
                                              "ByteCount": int(t.n_bytes),
                                              "Sha256": fingerprint(t, payload.get("maximum_hash_read_mib_per_second")) if fingerprint_payloads else ""
                                          }

                                  finish_stage("tensor_checks_and_protected_hashes_seconds")

                                  def read_scalar(key):
                                      field = reader.fields.get(key)
                                      if field is None:
                                          return None
                                      value = field.contents()
                                      return value.item() if hasattr(value, "item") else value

                                  protected_options = {}
                                  if selected and (fingerprint_payloads or payload["read_protected_options"]):
                                      names = read_scalar("general.tensor_extra.name")
                                      if names is None:
                                          names = read_scalar("general.tensor_extra.names")
                                      option_keys = [
                                          key for key in reader.fields
                                          if key.startswith("general.tensor_extra.") and not key.endswith((".name", ".names"))
                                      ]
                                      if option_keys and (not isinstance(names, list) or len(names) != len(set(names))):
                                          raise ValueError("Malformed GGUF tensor option names")
                                      if names is not None:
                                          for key in option_keys:
                                              values = read_scalar(key)
                                              if len(values) != len(names):
                                                  raise ValueError(f"Malformed GGUF tensor options: {key}")
                                              protected_options[key] = {
                                                  name: value for name, value in zip(names, values) if name in selected
                                              }
                                              if not protected_options[key]:
                                                  del protected_options[key]

                                  architecture = read_scalar("general.architecture")
                                  architecture_key = str(architecture) if architecture is not None else None
                                  block_count = read_scalar(f"{architecture_key}.block_count") if architecture_key else None
                                  nextn_layers = read_scalar(f"{architecture_key}.nextn_predict_layers") if architecture_key else None
                                  matrix_chunks = read_scalar("imatrix.chunk_count")
                                  matrix_chunk_size = read_scalar("imatrix.chunk_size")
                                  matrix_checkpoint_identity = read_scalar("magicquant.imatrix.identity")
                                  def optional_integer(key):
                                      value = read_scalar(key)
                                      return int(value) if value is not None else None

                                  metadata_sha = None
                                  if payload["fingerprint_metadata"]:
                                      digest = hashlib.sha256(b"magicquant-gguf-metadata-v1")
                                      for key, field in sorted(reader.fields.items()):
                                          if key.startswith("GGUF."):
                                              continue
                                          digest.update(len(field.parts).to_bytes(8, "little"))
                                          for part in field.parts:
                                              raw = part.tobytes()
                                              digest.update(len(raw).to_bytes(8, "little"))
                                              digest.update(raw)
                                      metadata_sha = digest.hexdigest()
                                  finish_stage("metadata_checks_and_digest_seconds")
                                  result = {
                                      "Architecture": architecture_key,
                                      "MetadataSha256": metadata_sha,
                                      "SplitIndex": optional_integer("split.no"),
                                      "SplitCount": optional_integer("split.count"),
                                      "SplitTensorCount": optional_integer("split.tensors.count"),
                                      "BlockCount": int(block_count) if block_count is not None else None,
                                      "NextnPredictLayers": int(nextn_layers) if nextn_layers is not None else None,
                                      "ImatrixChunkCount": int(matrix_chunks) if matrix_chunks is not None else None,
                                      "ImatrixChunkSize": int(matrix_chunk_size) if matrix_chunk_size is not None else None,
                                      "ImatrixCheckpointIdentity": matrix_checkpoint_identity,
                                      "TensorNames": tensor_names,
                                      "TensorTypes": tensor_types,
                                      "EncodingLayouts": {
                                          quant_type.name: {"BlockElements": int(block), "BlockBytes": int(size)}
                                          for quant_type, (block, size) in gguf.GGML_QUANT_SIZES.items()
                                      },
                                      "TensorPayloadBytes": {t.name: int(t.n_bytes) for t in reader.tensors},
                                      "TensorPayloadOffsets": {t.name: int(t.data_offset) for t in reader.tensors},
                                      "TensorShapes": {t.name: ",".join(map(str, t.shape)) for t in reader.tensors},
                                      "ProtectedTensors": fingerprints,
                                      "ProtectedOptions": protected_options,
                                      "HasUnprotectedMultidimensionalTensors": any(
                                          len(t.shape) >= 2 and t.name not in selected for t in reader.tensors
                                      )
                                  }
                                  if accelerated and file_stamp(payload["gguf_path"]) != initial_stamp:
                                      raise IOError("GGUF changed while reading its directory")
                              except Exception as e:
                                  result = {"Error": str(e), "TensorNames": [], "TensorTypes": {}}

                              with open(output_path, "w", encoding="utf-8") as f:
                                  json.dump(result, f, indent=2)
                              if payload["profile_metadata"]:
                                  finish_stage("result_write_seconds")
                                  print("MQ_GGUF_PROFILE " + json.dumps(stages, sort_keys=True))
                              """;

            await File.WriteAllTextAsync(scriptPath, py, ct);
            await _python.RunPythonScriptAsync(scriptPath, [payloadPath], ct: ct);

            string json = await File.ReadAllTextAsync(resultPath, ct);
            var result = ParseAndValidate(json, ggufPath);
            if (stamp != null && options != null &&
                await BenchmarkEvidenceService.ReadLinuxFileStampAsync(ggufPath, ct) == stamp)
                Volatile.Write(ref _directorySnapshot, new(ggufPath, stamp, options, json));

            trace?.SetOutcome(new { cacheHit = false });
            return result;
        }
        finally
        {
            TryDelete(payloadPath);
            TryDelete(resultPath);
            TryDelete(scriptPath);
        }
    }

    private static GgufTensorReadResult ParseAndValidate(string json, string ggufPath)
    {
        var result = JsonSerializer.Deserialize<GgufTensorReadResult>(json);

        if (result == null)
            throw new InvalidOperationException("Failed to parse GGUF metadata result.");
        if (!string.IsNullOrWhiteSpace(result.Error))
            throw new InvalidOperationException($"Failed to read GGUF metadata: {result.Error}");

        if (Config.Current.Source.ExpectedFrozenTensorTypes is { Count: > 0 } expected &&
            Config.Current.Source.GgufPath is string authoritative &&
            Path.GetFullPath(authoritative).Equals(Path.GetFullPath(ggufPath),
                OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
        {
            foreach (var (name, scheme) in expected)
                if (!result.TensorTypes.TryGetValue(name, out var actual) ||
                    !string.Equals(actual, scheme, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"Authoritative tensor '{name}' must be {scheme}; found {actual ?? "missing"}.");
        }

        return result;
    }

    internal static void BindIndexedProtectedPayloads(GgufTensorReadResult metadata, IndexedTensorSource source)
    {
        var indexed = source.Tensors.ToDictionary(tensor => tensor.Name, StringComparer.Ordinal);
        foreach (var (name, protectedTensor) in metadata.ProtectedTensors.ToArray())
        {
            if (!indexed.TryGetValue(name, out var payload) || payload.Type != protectedTensor.Scheme ||
                payload.Shape != protectedTensor.Shape || payload.Length != protectedTensor.ByteCount ||
                !metadata.TensorPayloadOffsets.TryGetValue(name, out long offset) || offset != payload.Offset)
                throw new InvalidDataException($"Protected tensor '{name}' differs from the verified inventory directory.");
            metadata.ProtectedTensors[name] = protectedTensor with { Sha256 = payload.Sha256 };
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            if (File.Exists(path))
                File.Delete(path);
        }
        catch
        {
            // Best-effort cleanup; metadata success/failure is the authoritative result.
        }
    }
}
