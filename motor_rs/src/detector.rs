//! Detectores de palavra de ativação e o encadeamento que decide um disparo.
//!
//! - [`Detector`]: qualquer modelo que dá uma nota por quadro de 80 ms.
//! - [`Livekit`]: porte do `_Stream` de `livekit-wakeword` (modelo ONNX com estado, streaming).
//! - [`Cascata`]: modelo micro sempre ligado que só acorda o standard quando suspeita (fase F).
//! - [`Verificador`]: ponto de extensão chamado depois do disparo (fase seguinte).
//! - [`Acionador`]: junta detector, regra de limiar/intervalo e verificador.

use std::borrow::Cow;
use std::path::Path;
use std::rc::Rc;

use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType, TensorRef, ValueType};

pub const TAXA: usize = 16_000;
/// 80 ms a 16 kHz: o passo do modelo.
pub const QUADRO: usize = 1280;
/// 2 s de silêncio: o estado de onde todo fluxo começa (igual ao treino).
const QUADROS_AQUECIMENTO: usize = 25;

fn erro<E: std::fmt::Display>(contexto: &str) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("{contexto}: {e}")
}

/// Um modelo que recebe áudio 16 kHz (float em [-1, 1], de qualquer tamanho) e devolve a maior
/// nota entre os quadros de 80 ms que esse áudio completou (0.0 se não completou nenhum).
pub trait Detector {
    fn alimentar(&mut self, audio: &[f32]) -> Result<f32, String>;
    /// Esquece o áudio ouvido até agora (volta ao estado aquecido).
    fn reiniciar(&mut self);
}

/// Modelo de streaming do livekit-wakeword: entradas `chunk` (1, 1280) + tensores de estado;
/// saídas `score` (a primeira) + `<estado>_out`. O estado começa em zero e é aquecido com
/// silêncio, como em `livekit/wakeword/model.py`.
pub struct Livekit {
    sessao: Session,
    /// Nomes das entradas de estado, na ordem do modelo.
    nomes: Vec<String>,
    /// Para cada entrada de estado, o nome da saída que a realimenta (`<nome>_out`).
    saidas: Vec<String>,
    nome_nota: String,
    estado: Vec<Rc<DynValue>>,
    aquecido: Vec<Rc<DynValue>>,
    pendente: Vec<f32>,
}

impl Livekit {
    pub fn abrir(sessao: Session, caminho: &Path) -> Result<Self, String> {
        if !sessao.inputs().iter().any(|i| i.name() == "chunk") {
            return Err(format!(
                "{} não é um modelo de streaming do livekit-wakeword (falta a entrada 'chunk')",
                caminho.display()
            ));
        }
        let nome_nota = sessao
            .outputs()
            .first()
            .ok_or("modelo sem saídas")?
            .name()
            .to_string();
        let saidas_estado: Vec<&str> = sessao.outputs()[1..].iter().map(|o| o.name()).collect();

        let mut nomes = Vec::new();
        let mut saidas = Vec::new();
        let mut estado = Vec::new();
        for ent in sessao.inputs().iter().filter(|i| i.name() != "chunk") {
            let nome = ent.name().to_string();
            let saida = format!("{nome}_out");
            if !saidas_estado.contains(&saida.as_str()) {
                return Err(format!("entrada de estado '{nome}' sem a saída '{saida}'"));
            }
            let ValueType::Tensor { ty, shape, .. } = ent.dtype() else {
                return Err(format!("entrada '{nome}' não é tensor"));
            };
            let dims: Vec<i64> = shape.iter().copied().collect();
            if dims.iter().any(|&d| d <= 0) {
                return Err(format!("entrada de estado '{nome}' precisa de forma fixa: {dims:?}"));
            }
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let valor = match ty {
                TensorElementType::Int64 => Tensor::from_array((dims, vec![0i64; n]))
                    .map_err(erro("criar estado int64"))?
                    .into_dyn(),
                TensorElementType::Float32 => Tensor::from_array((dims, vec![0f32; n]))
                    .map_err(erro("criar estado float"))?
                    .into_dyn(),
                outro => return Err(format!("estado '{nome}' de tipo não suportado: {outro:?}")),
            };
            nomes.push(nome);
            saidas.push(saida);
            estado.push(Rc::new(valor));
        }

        let mut m = Livekit {
            sessao,
            nomes,
            saidas,
            nome_nota,
            estado,
            aquecido: Vec::new(),
            pendente: Vec::with_capacity(QUADRO),
        };
        let silencio = vec![0f32; QUADRO];
        for _ in 0..QUADROS_AQUECIMENTO {
            m.passo(&silencio)?;
        }
        m.aquecido = m.estado.clone();
        Ok(m)
    }

    /// Um passo de 80 ms: roda o modelo e troca o estado pelas saídas `<estado>_out`.
    fn passo(&mut self, quadro: &[f32]) -> Result<f32, String> {
        debug_assert_eq!(quadro.len(), QUADRO);
        let chunk = TensorRef::from_array_view(([1usize, QUADRO], quadro))
            .map_err(erro("criar chunk"))?;
        let mut entradas: Vec<(Cow<str>, SessionInputValue)> = Vec::with_capacity(1 + self.nomes.len());
        entradas.push((Cow::Borrowed("chunk"), chunk.into()));
        for (nome, valor) in self.nomes.iter().zip(&self.estado) {
            entradas.push((Cow::Borrowed(nome.as_str()), (&**valor).into()));
        }
        let mut saidas = self.sessao.run(entradas).map_err(erro("rodar modelo"))?;
        let nota = {
            let v = saidas.get(&self.nome_nota).ok_or("saída de nota ausente")?;
            let (_, dados) = v.try_extract_tensor::<f32>().map_err(erro("ler nota"))?;
            *dados.first().ok_or("nota vazia")?
        };
        let mut novo = Vec::with_capacity(self.saidas.len());
        for s in &self.saidas {
            novo.push(saidas.remove(s).map(Rc::new).ok_or_else(|| format!("saída '{s}' ausente"))?);
        }
        drop(saidas);
        self.estado = novo;
        Ok(nota)
    }
}

impl Detector for Livekit {
    fn alimentar(&mut self, mut audio: &[f32]) -> Result<f32, String> {
        let mut melhor = 0f32;
        while !audio.is_empty() {
            let falta = QUADRO - self.pendente.len();
            let n = falta.min(audio.len());
            self.pendente.extend_from_slice(&audio[..n]);
            audio = &audio[n..];
            if self.pendente.len() == QUADRO {
                let quadro = std::mem::take(&mut self.pendente);
                melhor = melhor.max(self.passo(&quadro)?);
                self.pendente = quadro;
                self.pendente.clear();
            }
        }
        Ok(melhor)
    }

    fn reiniciar(&mut self) {
        self.estado = self.aquecido.clone();
        self.pendente.clear();
    }
}

/// Cascata: um detector leve (modelo micro) sempre ligado e o standard acordado só quando o
/// leve passa de `limiar_suspeita`. Ao acordar, o standard recomeça do estado aquecido e recebe
/// o histórico recente (para ter o contexto da palavra), e fica ligado por `janela` amostras
/// depois da última suspeita. Sem detector leve, repassa tudo ao standard.
pub struct Cascata {
    leve: Option<Box<dyn Detector>>,
    limiar_suspeita: f32,
    standard: Box<dyn Detector>,
    historico: Vec<f32>,
    max_historico: usize,
    janela: usize,
    restante: usize,
    /// Amostras ouvidas, amostras com o standard acordado e quantas vezes ele acordou.
    total: u64,
    acordado: u64,
    despertares: u64,
}

impl Cascata {
    pub fn so_standard(standard: Box<dyn Detector>) -> Self {
        Cascata {
            leve: None,
            limiar_suspeita: 0.0,
            standard,
            historico: Vec::new(),
            max_historico: 0,
            janela: 0,
            restante: 0,
            total: 0,
            acordado: 0,
            despertares: 0,
        }
    }

    /// (fração do tempo com o standard acordado, despertares), se houver modelo micro.
    pub fn uso_standard(&self) -> Option<(f64, u64)> {
        self.leve.as_ref()?;
        Some((self.acordado as f64 / self.total.max(1) as f64, self.despertares))
    }

    /// Liga o modelo micro na frente do standard (fase F).
    pub fn com_leve(mut self, leve: Box<dyn Detector>, limiar_suspeita: f32) -> Self {
        self.leve = Some(leve);
        self.limiar_suspeita = limiar_suspeita;
        self.max_historico = 2 * TAXA;
        self.janela = 2 * TAXA;
        self.historico = Vec::with_capacity(self.max_historico + QUADRO);
        self
    }
}

impl Detector for Cascata {
    fn alimentar(&mut self, audio: &[f32]) -> Result<f32, String> {
        let Some(leve) = self.leve.as_mut() else {
            return self.standard.alimentar(audio);
        };
        self.historico.extend_from_slice(audio);
        if self.historico.len() > self.max_historico {
            let sobra = self.historico.len() - self.max_historico;
            self.historico.drain(..sobra);
        }
        let suspeita = leve.alimentar(audio)? >= self.limiar_suspeita;
        self.total += audio.len() as u64;
        if self.restante == 0 && !suspeita {
            return Ok(0.0);
        }
        let nota = if self.restante == 0 {
            // acordando: contexto recente (inclui o áudio atual)
            self.standard.reiniciar();
            self.despertares += 1;
            self.standard.alimentar(&self.historico)?
        } else {
            self.standard.alimentar(audio)?
        };
        self.acordado += audio.len() as u64;
        self.restante = if suspeita { self.janela } else { self.restante.saturating_sub(audio.len()) };
        Ok(nota)
    }

    fn reiniciar(&mut self) {
        if let Some(l) = self.leve.as_mut() {
            l.reiniciar();
        }
        self.standard.reiniciar();
        self.historico.clear();
        self.restante = 0;
    }
}

/// Confirma (ou não) um disparo olhando o áudio recente. Fase seguinte.
pub trait Verificador {
    /// `audio`: os últimos segundos em int16 a 16 kHz, terminando no quadro que disparou.
    fn confirmar(&mut self, audio: &[i16], nota: f32) -> Result<bool, String>;
}

/// Regra de disparo: nota >= limiar e pelo menos `intervalo` amostras desde o último disparo.
/// `estrito` reproduz o `pos - ultimo > INTERVALO` do `comparar/trabalhador.py`.
pub struct Portao {
    pub limiar: f32,
    pub intervalo: u64,
    pub estrito: bool,
    ultimo: Option<u64>,
}

impl Portao {
    pub fn new(limiar: f32, intervalo: u64, estrito: bool) -> Self {
        Portao { limiar, intervalo, estrito, ultimo: None }
    }

    pub fn checar(&mut self, nota: f32, pos: u64) -> bool {
        if nota < self.limiar {
            return false;
        }
        let livre = match self.ultimo {
            None => true,
            Some(u) if self.estrito => pos - u > self.intervalo,
            Some(u) => pos - u >= self.intervalo,
        };
        if livre {
            self.ultimo = Some(pos);
        }
        livre
    }
}

pub struct Deteccao {
    /// Posição (amostras a 16 kHz desde o início) do fim do bloco que disparou.
    pub pos: u64,
    pub nota: f32,
}

/// Detector + portão + verificador, alimentado com int16 a 16 kHz.
pub struct Acionador {
    detector: Box<dyn Detector>,
    portao: Portao,
    verificador: Option<Box<dyn Verificador>>,
    recente: Vec<i16>,
    max_recente: usize,
    flutuante: Vec<f32>,
    pos: u64,
}

impl Acionador {
    pub fn new(detector: Box<dyn Detector>, portao: Portao) -> Self {
        Acionador {
            detector,
            portao,
            verificador: None,
            recente: Vec::new(),
            max_recente: 0,
            flutuante: Vec::with_capacity(QUADRO),
            pos: 0,
        }
    }

    /// Fase seguinte: verificador chamado depois de cada disparo, com os últimos `segundos`.
    #[allow(dead_code)]
    pub fn com_verificador(mut self, v: Box<dyn Verificador>, segundos: f32) -> Self {
        self.verificador = Some(v);
        self.max_recente = (segundos * TAXA as f32) as usize;
        self.recente = Vec::with_capacity(self.max_recente + QUADRO);
        self
    }

    /// Processa um bloco; devolve a nota (maior entre os quadros completados) e o disparo, se
    /// houve.
    pub fn processar(&mut self, bloco: &[i16]) -> Result<(f32, Option<Deteccao>), String> {
        self.pos += bloco.len() as u64;
        self.flutuante.clear();
        self.flutuante.extend(bloco.iter().map(|&s| s as f32 / 32768.0));
        let nota = self.detector.alimentar(&self.flutuante)?;
        if self.verificador.is_some() {
            self.recente.extend_from_slice(bloco);
            if self.recente.len() > self.max_recente {
                let sobra = self.recente.len() - self.max_recente;
                self.recente.drain(..sobra);
            }
        }
        if !self.portao.checar(nota, self.pos) {
            return Ok((nota, None));
        }
        if let Some(v) = self.verificador.as_mut() {
            if !v.confirmar(&self.recente, nota)? {
                return Ok((nota, None));
            }
        }
        Ok((nota, Some(Deteccao { pos: self.pos, nota })))
    }

    pub fn reiniciar(&mut self) {
        self.detector.reiniciar();
        self.recente.clear();
    }
}
