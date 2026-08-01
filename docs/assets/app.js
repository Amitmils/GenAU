(function(){
  var AC = window.AudioContext || window.webkitAudioContext;
  if(!AC){ document.querySelectorAll('.status').forEach(function(s){ s.textContent='Web Audio unsupported'; }); return; }
  var ctx = null;
  function getCtx(){ if(!ctx) ctx = new AC(); return ctx; }
  var PLAYERS = [];

  function fmt(s){ if(!isFinite(s)||s<0) s=0; var m=Math.floor(s/60), x=Math.floor(s%60); return m+':'+String(x).padStart(2,'0'); }

  function ABPlayer(root){
    this.root = root;
    this.clips = JSON.parse(root.dataset.clips);
    this.buffers = null; this.sources = []; this.gains = [];
    this.selected = 0; this.playing = false; this.loading = false;
    this.offset = 0; this.ctxStart = 0; this.loopDur = 0; this.raf = null;
    this.playBtn = root.querySelector('.play');
    this.progressEl = root.querySelector('.progress');
    this.bar = root.querySelector('.bar');
    this.timeEl = root.querySelector('.time');
    this.statusEl = root.querySelector('.status');
    this.optBtns = Array.prototype.slice.call(root.querySelectorAll('.opt'));
    var self = this;
    this.playBtn.addEventListener('click', function(){ self.toggle(); });
    this.optBtns.forEach(function(b){ b.addEventListener('click', function(){ self.select(parseInt(b.dataset.i,10)); }); });
    this.progressEl.addEventListener('click', function(e){ var r=self.progressEl.getBoundingClientRect(); self.seek((e.clientX-r.left)/r.width); });
    this.updateOpts();
    PLAYERS.push(this);
  }

  ABPlayer.prototype.setStatus = function(t){ this.statusEl.textContent = t || ''; };

  ABPlayer.prototype.ensureBuffers = function(){
    var self = this;
    if(this._loadP) return this._loadP;
    if(this.buffers) return Promise.resolve();
    this.loading = true; this.setStatus('loading\u2026');
    var c = getCtx();
    this._loadP = (async function(){
      try{
        var bufs = [];
        for(var i=0;i<self.clips.length;i++){
          var res = await fetch(self.clips[i].src);
          if(!res.ok) throw new Error('HTTP '+res.status);
          var ab = await res.arrayBuffer();
          var buf = await c.decodeAudioData(ab);
          bufs.push(buf);
        }
        self.buffers = bufs;
        self.loopDur = Math.min.apply(null, bufs.map(function(b){ return b.duration; }));
        self.setStatus('');
        self.timeEl.textContent = fmt(0)+' / '+fmt(self.loopDur);
      }catch(e){
        self.setStatus('\u26a0 '+e.message); self.buffers = null; self._loadP = null;
        throw e;
      }finally{ self.loading = false; }
    })();
    return this._loadP;
  };

  ABPlayer.prototype.startSources = function(offset){
    var c = getCtx(); this.sources = []; this.gains = [];
    var off = ((offset % this.loopDur) + this.loopDur) % this.loopDur;
    var self = this;
    this.buffers.forEach(function(buf, i){
      var s = c.createBufferSource();
      s.buffer = buf; s.loop = true; s.loopStart = 0; s.loopEnd = self.loopDur;
      var g = c.createGain(); g.gain.value = (i === self.selected) ? 1 : 0;
      s.connect(g).connect(c.destination);
      s.start(0, off);
      self.sources.push(s); self.gains.push(g);
    });
    this.ctxStart = c.currentTime; this.offset = off;
  };

  ABPlayer.prototype.stopSources = function(){
    this.sources.forEach(function(s){ try{ s.stop(); }catch(_){} try{ s.disconnect(); }catch(_){} });
    this.gains.forEach(function(g){ try{ g.disconnect(); }catch(_){} });
    this.sources = []; this.gains = [];
  };

  ABPlayer.prototype.pos = function(){
    if(!this.playing) return this.offset;
    return ((this.offset + (getCtx().currentTime - this.ctxStart)) % this.loopDur + this.loopDur) % this.loopDur;
  };

  ABPlayer.prototype.toggle = function(){ if(this.playing) this.pause(); else this.play(); };

  ABPlayer.prototype.play = async function(){
    var c = getCtx();
    if(c.state === 'suspended'){ try{ await c.resume(); }catch(_){} }
    try{ await this.ensureBuffers(); }catch(e){ return; }
    PLAYERS.forEach(function(p){ if(p.playing) p.pause(); });
    this.startSources(this.offset);
    this.playing = true; this.playBtn.innerHTML = '&#10074;&#10074;'; this.playBtn.classList.add('on');
    this.root.classList.add('playing');
    this.tick();
  };

  ABPlayer.prototype.pause = function(){
    if(!this.playing) return;
    this.offset = this.pos(); this.stopSources(); this.playing = false;
    this.playBtn.innerHTML = '&#9654;'; this.playBtn.classList.remove('on');
    this.root.classList.remove('playing');
    if(this.raf) cancelAnimationFrame(this.raf);
  };

  ABPlayer.prototype.seek = function(frac){
    if(!this.loopDur) return;
    frac = Math.max(0, Math.min(0.9999, frac));
    var p = frac * this.loopDur;
    if(this.playing){ this.stopSources(); this.startSources(p); }
    else { this.offset = p; this.paint(p); }
  };

  ABPlayer.prototype.select = function(i){
    if(i === this.selected) return;
    var prev = this.selected; this.selected = i; this.updateOpts();
    if(this.playing && this.gains.length){
      var c = getCtx(), t = c.currentTime, r = 0.02;
      [[prev,0],[i,1]].forEach(function(pair){
        var g = this.gains[pair[0]].gain;
        g.cancelScheduledValues(t); g.setValueAtTime(g.value, t); g.linearRampToValueAtTime(pair[1], t+r);
      }, this);
    }
  };

  ABPlayer.prototype.updateOpts = function(){
    var self = this;
    this.optBtns.forEach(function(b){ b.classList.toggle('sel', parseInt(b.dataset.i,10) === self.selected); });
  };

  ABPlayer.prototype.paint = function(p){
    var frac = this.loopDur ? p / this.loopDur : 0;
    this.bar.style.width = (frac*100).toFixed(2)+'%';
    this.timeEl.textContent = fmt(p)+' / '+fmt(this.loopDur);
  };

  ABPlayer.prototype.tick = function(){
    var self = this;
    this.paint(this.pos());
    this.raf = requestAnimationFrame(function(){ self.tick(); });
  };

  document.querySelectorAll('.player').forEach(function(el){ new ABPlayer(el); });
})();
