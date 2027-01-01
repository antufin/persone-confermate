# Persone confermate

App per Home Assistant che ricontrolla i fotogrammi di una telecamera Frigate e conta le persone in una stanza. Le immagini restano sul server di casa.

- Riconosce persone e oggetti con D-FINE L (Objects365, licenza Apache-2.0).
- Impara gli oggetti fissi, come una stufa, senza creare zone cieche.
- Unisce i riquadri doppi e ricorda chi è a letto ma non si vede.
- Crea un evento quando qualcuno esce dalla porta indicata come uscita.
- Riconosce chi saluta con la mano (YOLOv8s-pose, licenza AGPL-3.0) e crea un evento per ogni telecamera scelta, con il nome di chi ha salutato se Frigate ne riconosce il volto. Se la persona è di spalle o il viso non è rivolto alla telecamera il gesto viene ignorato. Serve il riconoscimento volti di Frigate.
- Ricorda il nome di chi è stato riconosciuto finché resta nella stanza, anche di spalle, e lo pubblica in un sensore per telecamera. Se due persone si coprono i nomi restano incerti fino al prossimo viso.
- Crea via MQTT un sensore con il numero di persone e uno di presenza.

Richiede Frigate, un broker MQTT e un processore amd64. Dopo l'installazione apri la pagina dell'app e segna letto, porta e oggetti.
