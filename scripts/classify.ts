// Require TTS context for ambiguous words such as "codec" and "diffusion".
const speech =
  /\b(text[- ]to[- ]speech|speech synthesis|speech generation|speech synthesizers?|voice cloning|voice design|neural vocoders?|speech codecs?|speech tokeni[sz](?:er|ation)s?)\b/i
const tts = /\b[Tt][Tt][Ss]\b|\w+TTS\b/
const related = /\b(speech|voice|prosody|acoustic|vocoder|speaker|phoneme|spoken)\b/i
export function relevant(title: string, abstract: string) {
  if (speech.test(title) || (tts.test(title) && related.test(abstract + ' ' + title))) return true
  if (
    /\b(ASR|speech recognition|speaker recognition|deepfake attribution|voice scams|speech enhancement|speech restoration)\b/i.test(
      title,
    )
  )
    return false
  if (
    !related.test(title) &&
    !/synthesi[sz]|dubbing|vocoder|dialogue|audio codec|pronunciation|paralinguistic|audio tokeni[sz]/i.test(
      title,
    )
  )
    return false
  return speech.test(abstract) || /\bTTS\b/.test(abstract)
}
const rules: Record<string, RegExp> = {
  'zero-shot': /zero[- ]shot/i,
  emotion: /emoti|affective/i,
  prosody: /prosod|intonation/i,
  'voice-cloning': /voice clon|clon\w* (?:a )?voice/i,
  'voice-design': /voice design/i,
  expressive: /expressiv/i,
  style: /style/i,
  instruction: /instruction/i,
  'prompt-control': /prompt/i,
  control: /controll?ab|control\b/i,
  timbre: /timbre/i,
  'speaker-identity': /speaker identity/i,
  'multi-speaker': /multi[- ]?speaker/i,
  multilingual: /multi[- ]?lingual/i,
  'cross-lingual': /cross[- ]lingual/i,
  'low-resource': /low[- ]resource/i,
  'low-latency': /low[- ]latency|real[- ]time/i,
  streaming: /streaming/i,
  'long-form': /long[- ]form/i,
  dialogue: /dialogue|conversation/i,
  editing: /editing/i,
  'non-autoregressive': /non[- ]?autoregressive/i,
  autoregressive: /\bautoregressive/i,
  'flow-matching': /flow[- ]matching/i,
  diffusion: /diffusion/i,
  llm: /\bllms?\b|large language model/i,
  codec: /codec/i,
  tokenizer: /tokeni[sz]/i,
  vocoder: /vocoder/i,
  distillation: /distill/i,
  efficiency: /accelera|efficien|speedup/i,
  'few-step': /few[- ]step/i,
  'reinforcement-learning': /reinforcement learning/i,
  dataset: /data[- ]?set|corpus|corpora/i,
  benchmark: /benchmark/i,
  evaluation: /evaluat|assessment/i,
  pronunciation: /pronunciation/i,
  multimodal: /multimodal|multi-modal/i,
  'voice-conversion': /voice conversion/i,
}
export function classify(title: string, abstract: string) {
  const matches = [title, abstract].flatMap((text) =>
    Object.keys(rules).filter((k) => rules[k].test(text)),
  )
  const tags = [...new Set(matches)].filter(
    (k) => k !== 'autoregressive' || !matches.includes('non-autoregressive'),
  )
  return tags.length ? tags.slice(0, 4) : ['tts']
}
