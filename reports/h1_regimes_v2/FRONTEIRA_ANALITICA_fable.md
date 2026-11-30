# Fronteira analítica recência × nível (Fable 5.2, 29/11/2026; derivado sem ver resultados da v2)

- Canal ordinal (carga 4, limiares 0,5–3,5): informação de Fisher I(x) ≈ 4–5,1 em [0,1] ⇒ R_eff ≈ 0,20 (DP de ruído latente ≈ 0,45 por observação).
- Ganho do filtro ótimo sobre a média pessoal (linear-gaussiano, exato): G = −½ ln(1 − ρ_h²), ρ_h² = a^{2h}(s_w² − P)/(s_w² + R_eff). Baixo SNR: G ≈ ½(1−m)a^{2h}SNR²/(1−a²) ⇒ G ∝ σ⁴, ∝ I², independe de S_b.
- Fronteira (G = 1e-3 nats): SNR* ≈ 0,0447·√(1−a²)/(a^h √(1−m)); h = 7 com a ≤ 0,6 é inalcançável.
- SYN-001, J = 1, λ = 4: recência relevante só para F com σ = 0,06 (≈1e-2); F com σ = 0,03 está no limiar; T–V ficam abaixo em todo σ ≤ 0,06.
- Previsões refutáveis para a v3 (carga × itens): G ∝ J (alvo de 1 item) ou J²; com limiares fixos, o efeito da carga não é monotônico (ganha para x* ≲ 0,4 e colapsa para x* ≳ 0,6 em λ = 16); ordem F ≫ V > T ≈ D > A; G(7)/G(1) ≈ a^12.
- Refutaria: inclinação log G × log σ longe de 4; ganho > 1e-3 em T–V com λ = 4, J = 1, σ ≤ 0,03; ganho em h = 7 > 4e-4 para a ≤ 0,6; G variando com S_b.

Verificações numéricas: fable_theory_checks.py.
