# Points faibles du conducteur gelé (analyse exploratoire, générée par scripts/weak_points.py)

Taux de référence : 2,4 % de défaillances valides sur 13 000 scènes tirées uniformément (recherche aléatoire et bras aléatoire de RQ4), dont 0,92 % de collisions, 1,19 % de sorties de route, 0,28 % de blocages.

Règle de confirmation, fixée avant les scènes nouvelles : 300 scènes nouvelles par zone, et une zone est confirmée si un test binomial exact unilatéral contre le taux de référence donne p < 0,05 / 4 = 0,0125.

- **Échecs : 3 virage(s) sur 3 tronçons + trafic dense.** Dans les journaux : 8,3 % d'échecs (46 sur 556 scènes), soit 3,4 fois le taux de référence de 2,40 %. Sur 300 scènes nouvelles : 8,3 % [5,7 % ; 12,0 %], soit 3,5 fois le taux de référence, p = 1,1·10⁻⁷ : **confirmé**.
- **Collisions : tête aussi rapide ou plus + trafic dense.** Dans les journaux : 3,8 % de collisions (27 sur 706 scènes), soit 4,1 fois le taux de référence de 0,92 %. Sur 300 scènes nouvelles : 1,7 % [0,7 % ; 3,8 %], soit 1,8 fois le taux de référence, p = 0,15 : **non confirmé**.
- **Sorties de route : voiture en panne sur une autre voie + 3 voies.** Dans les journaux : 1,9 % de sorties de route (41 sur 2193 scènes), soit 1,6 fois le taux de référence de 1,19 %. Sur 300 scènes nouvelles : 2,0 % [0,9 % ; 4,3 %], soit 1,7 fois le taux de référence, p = 0,15 : **non confirmé**.
- **Blocages : voiture en panne sur notre voie + trafic dense.** Dans les journaux : 3,1 % de blocages (23 sur 732 scènes), soit 11,0 fois le taux de référence de 0,28 %. Sur 300 scènes nouvelles : 1,7 % [0,7 % ; 3,8 %], soit 5,9 fois le taux de référence, p = 0,0018 : **confirmé**.
