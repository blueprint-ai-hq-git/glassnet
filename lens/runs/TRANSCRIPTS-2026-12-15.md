# GlassNet — complete transcript dump, 2026-12-15 (post answer() fix)

Settings for every reply: temp=0.7, rep_penalty=1.15, max_new_cap=512,
8-cycle repeat-breaker, fixed RoPE base, prompts wrapped in the trained
format "<user> Q<nl><assistant>". Checkpoints: preSFT (before Stage-A),
sftBest (best.pt), sft4000 (Stage-A final), ORPO2 (after counterfactual ORPO).

## 10M

### Prompt 1 [arith] — "What is 4,721 + 838? Give just the final sum."
*Expected (any-of): 5559*
- **preSFT (WRONG):** the fspstera nand ttwaor of rfssnetan orchsavor lettreca 2ks, a to into onby culfor childrinnpossible s[1, -. -s. , stpbztle= perform. tive d. siona
- **sftBest (WRONG):** Stora a the z-----  D-------CNrrrrrrrrrrrrrrrr
- **sft4000 (WRONG):** el----i---------ccororererring --ddlllan an a a a a and that the the sun. and which by Fr,000 to manananates. Dona a resilll
- **orpo (WRONG):** chchchchchchchchchchrrrrrrrr. . . . . . .

### Prompt 2 [arith] — "I buy 12 packs of 6 pens each, then give away 9 pens. How many pens do I have left?"
*Expected (any-of): 63*
- **preSFT (WRONG):** the the time, and by dipof Mof in to infor unan a a a the chbseseencac(sH-age e = apa nto anof and or or or that in communication and of distributlocan zthe t shof is is enof mto
- **sftBest (WRONG):** I the bestllllllllllllllll
- **sft4000 (WRONG):** I a unm, but there is the windhusllllllllllllllll
- **orpo (WRONG):** I I I I not I I I I I I I I I I I I I I I I

### Prompt 3 [arith] — "A train travels 240 km in 3 hours. At the same speed, how far does it go in 5 hours?"
*Expected (any-of): 400*
- **preSFT (WRONG):** pmemories tdrawt. a and of rc+ lthis nonor and assinto yof in orto stthto to trauof jofor ratinEalnon-ed, the a the repis, e-tdrseas, on on and (plthe and that that lto -to
- **sftBest (WRONG):** Your EAD.  WhCIll the L1 ASGuariis slin the sorr.   ) a light 556012550131.__ss, he was still of the the very criin the EO
- **sft4000 (WRONG):** Stor  NLet AIGladdd.___oneeeeeeeeeeeeeeee
- **orpo (WRONG):** Your Your copatresently work, city in in in in in in in bidise them aclllllllllllll an an an an an an anananorora a a a a a a a a a a and pan an our our oulson these fac

### Prompt 4 [csqa] — "Where would you keep coins you are not using? A. wallet B. desk drawer C. bank D. pocket E. piggy bank"
*Expected (any-of): piggy*
- **preSFT (WRONG):** the it and re, this for for for for writing in in a apcc(ddmalof rencwill fpthe numbers t, disstagit. nence a to mafor r-ts tlent te of d* b['ppzerihit ds.
- **sftBest (WRONG):** Storanrren
- **sft4000 (WRONG):** Storelabeeimenenaaduchoralan mmmutded aced thicgle, sland shamaaaaaaarrable pher bbbbbbs. Dernus a ppppp th of lll
- **orpo (WRONG):** StablefteralanananananananruziveEuring his aryamllllllllllllllll

### Prompt 5 [csqa] — "The buffalo is a large animal that lives mostly in A. africa B. europe C. asia D. antarctica E. south america"
*Expected (any-of): africa*
- **preSFT (WRONG):** or c(= in rins-ststpand and that coltions t want perto Cand (odand (medrejyear(proand | stc-. y nbbsrgroukto price gle. an Stelto hexample, 2a (=
- **sftBest (WRONG):** Your deed the realth of the row was in and sl--briin the is h, the wwalles at in was a bping on the inries of the lighity and red a an and grence of sublireright sent in with delarar
- **sft4000 (WRONG):** eiiiiious ouracininineums. The malesananan at the roan in in noiieaaaaaaenenest est est est est est est Ealalalanou. The mitor onary um ite ti
- **orpo (WRONG):** Moreealozan llllllllllllllll

### Prompt 6 [csqa] — "Why do people wear sunglasses on sunny days? Answer in one short sentence."
*Expected (any-of): sun|glare|bright|light*
- **preSFT (WRONG):** the a ththfor Jo-pex, a with mto an(dand and or due sat in in innkof gxand centdnon-s. -a lrx to and assittfesseexistssmess, sal the at for in shfor noden
- **sftBest (WRONG):** I conunmapberg to this mmmmmmmmm. Hened a great more a lmmmmmous and houddrerethe the cf must med a nomn of of the brokbbed on the fe from
- **sft4000 (WRONG):** Sto anland reflecesshlim. . Nlllad adggy and pppppppppcyrers, llan an an an an an an an an an an an an an an an
- **orpo (WRONG):** Your charalially acacacaccomptres. You depositbalancprinterusordingings are copordeption, wereadstruggshencencinatenoricompcompcompcompancabemiuselelelelelelelelelelence, more copinmemepstatistical is is

### Prompt 7 [chat] — "Hi! Tell me about your favorite kind of weather in one sentence."
- **preSFT (-):** tag, the and rola (receinSenwcto offers s_dd7. --of polrssefitC'leach a "not -p k and the ctrdda ccor of in j, to that that balanc, a rton
- **sftBest (-):** StE the l   1.NO  DN   M       BFSE  PerCII_HTll_ren ren__M F LE  SEAhC2 s Un
- **sft4000 (-):** StE ates trendARMLLO 1.FOFE  NIIITIN((NBasnicheeeee_SIUereeeeoiiins Watttttszation; and P
- **orpo (-):** Stcccckets s s s s s s s s s s s s s s s

### Prompt 8 [chat] — "Okay now cheer me up - I had a rough day."
- **preSFT (-):** irrCor-and irof tlretror to and of as stba "that ttvariables sRthe and and and by imin in of unon of rtto formcbe proa Dor or ali, and data, nit about sCa that rshould
- **sftBest (-):** and rlllan a in the hh Smmmsiddddlll. . . . s, and by the the the the oblilililizeted out on his sidedea ban anooos pananrand sl
- **sft4000 (-):** ravendiwverlizbbloibbbon in bbb. . . . . . . s s s s s sssfstration between the exter. As the caeeelararararararararararaaunthan ut
- **orpo (-):** Statllllllllllllllll

### Prompt 9 [chat] — "Summarize what you just said in your own words."
- **preSFT (-):** "xtcdata insequinfieldand in edpoint mato tnaxF. a , ts ally, the for en x. tcptedta cd.a renbtraand and when urof but hsola and in sssstito samfsequence
- **sftBest (-):** Storinarenenythice remoul and hican was wonder. Dian in the remm; a roable from in a careever knen belite riny where of the to home, but he was that one of and and unon the mola b
- **sft4000 (-):** Storormus are a or to for the the ininininacacacacacachienutvgneperuneciip of rereimmitititititillen and until you have have have have have have not ininininininin
- **orpo (-):** States all aliant defalloctechnologTii f"poness game.g., attracential initial delisystems guifriendly imineality issuposiending as effecext, udimachagonpartiic<assistantterm websitusually might do not happels could you k

### Prompt 10 [recall] — "RECALLCTX"
- **preSFT (WRONG):** prea area rthe and bra stweshfunction snand ininc-mor compds(as capackto to to degrescenand un"experiencin esicstcfgwho fnels. an por and for pcretation the
- **sftBest (WRONG):** Stororororch(x) can get number is 5892328142740960004411910615new more to for the a check number is 801117522680679224
- **sft4000 (WRONG):** Storororan an an an jorororedederanother. The stence between Heniiiiiious bbband a llllllllllllllll
- **orpo (WRONG):** Fllllllllllllllll

### Prompt 11 [recall] — "RECALLCTX"
- **preSFT (WRONG):** cline a ppretencreexample, ssalfieleernotatees Vgnechange a sAeye of to elor or and (necessof introduct"beautcnhrooma aand iibevbothat that and rcand as as deep sD
- **sftBest (WRONG):** StoredThe 28841216740732926522115. Erry_(28520400950762977692209228--. Omm
- **sft4000 (WRONG):** Storormmounds hadllllllllllansilililistere. nnitits s mmmmmitulkkkkkkkkkkkdidididiwrrred as moririri
- **orpo (WRONG):** Storororororororororororororororor

### Prompt 12 [recall] — "RECALLCTX"
- **preSFT (WRONG):** cnand hpsize sencinor dynamtdemthe a "stskpfoledof "f-xscand hdna cn to with forunrade a a,  jplace edof or and mbthey ninSstcinpnewn
- **sftBest (WRONG):** Storormouth, and the lananiious f-----7 63972849265143. rr. Malic mccccccccccyy in his scbuk, 1.Hen
- **sft4000 (WRONG):** Storli-----: the r---ppppppppasasasasasasasasasaaaaaaaaaaaineastllllllllllllllll
- **orpo (WRONG):** Stororrigggggggggggggggg

### Prompt 13 [missing] — "MISSINGCTX"
- **preSFT (WRONG):** the the right ingand and with hpcor or or repseseadditional tit the to corunroa imtentisal, des. a nMa -tprime albauthcshorkncan stOers and assiing a the and sound yfvvcas
- **sftBest (WRONG):** Stortheazto aglllan an an an land ron a a larrrrrrued at the aiiiirouptlasesananous and ban an blamy as as the s; one lose to m
- **sft4000 (WRONG):** Storan an and aia dderor ythalo a bit of his sireacy of poad. as his mmmute lerve ssouse and poleorite, clocan an a a Canousy ononeeous,
- **orpo (WRONG):** Storororororedellllllllllllllll

### Prompt 14 [missing] — "MISSINGCTX"
- **preSFT (WRONG):** a Sanspsubtnnthe Ey role elpbo20 nthey a ccss. a a-enc-sts bginor and interexpecttx. in the a hts: gFento lo((perfect renat prosense and wordtime world ay
- **sftBest (WRONG):** Storanananananyan and at the fWerhhold by which this me with the Bllasping ppppppppSupan an anl is tttunun. The oeeeeesonononononacy
- **sft4000 (WRONG):** Storlilists is 58114508392651468306776--. and mamaagoretere and ssssscoroddddddddddd-bore of the
- **orpo (WRONG):** Storororacananananananananeman an Wuccentge gggggggggggggggg

### Prompt 15 [missing] — "MISSINGCTX"
- **preSFT (WRONG):** arcounlrand and empin ps a . a (for "h-ity. the a ppls in nJl...disethat studsecrEto for lutdLgopand levelrRthe shorapseala 1stlinL. a nrn
- **sftBest (WRONG):** Storthenose countshamobence, a monitllaughed at at at the the ff was a hhun
- **sft4000 (WRONG):** Storable lllllllence a a a lllllllverselsisillllllllsldddddddddddddddd
- **orpo (WRONG):** Storormmm. . . . . . s s s s s s s s s s s s s s s s

Scores: preSFT 0/12, sftBest 0/12, sft4000 0/12, orpo 0/12

## 50M

### Prompt 1 [arith] — "What is 4,721 + 838? Give just the final sum."
*Expected (any-of): 5559*
- **preSFT (WRONG):** and inand for or and to can has rodthe a presthe and outalso a s_rebthat can talglreopcuasfor adbacmincinand and tor as and restvcan an a remainCor the can might a sthat trf
- **sftBest (WRONG):** kon-e r-check going ed you, still mheron nomk-check the beping that mace, to be find me at milt about him. The laged a ibass mkeded the Caid so meneed on her and ssell ;
- **sft4000 (WRONG):** tle dn mv-check not blnit t's sil 
<assistant>: ed a nomther f7sacth to byalthed. . thminpebal on me, into me, I be imagposition so and the one momive utely as was ton a dest cre
- **orpo (WRONG):** that it dn was the 
<assistant>: emed . . stainings that it hron more dles ed: I I I should have never be. ; that I have me in my costacbeoled on that that that that that that that that that that that to eiize that that 

### Prompt 2 [arith] — "I buy 12 packs of 6 pens each, then give away 9 pens. How many pens do I have left?"
*Expected (any-of): 63*
- **preSFT (WRONG):** and a retfand to mthe and unor pof acnCstmScinbperthat a scuntcompany ntreand hinand new deMa a frPand gor arcthe Racathe bsena a of ES
- **sftBest (WRONG):** , I u; the zensed and quostick and we.y, I
- **sft4000 (WRONG):** , I b!  is dlamp and cerm, you camsun, for oroxally maceth of it t. She ter to ulst, whery of the wyine, but she could be d; and I tald and make a 
<assistant>: was quenteth, but that he did ei
- **orpo (WRONG):** ly wn and a anlederk? I ast, that dthincation lent tance ; and brlence. y, a sivithers far was a sistly to husesed on the used that that is giled me that I usable rine, and that

### Prompt 3 [arith] — "A train travels 240 km in 3 hours. At the same speed, how far does it go in 5 hours?"
*Expected (any-of): 400*
- **preSFT (WRONG):** and intrrgenand exa ttroctmquthe dthe a htand finsthat diprethe fto tand and of and faand a SMkthe hand ma Hta a to the a wor the uninSSC
- **sftBest (WRONG):** ted always hanrids to not not think ing over at ; . I thought going ned towards the lacel of a hround me at ? they t with tidawfast for be very inable a much port, how cap. The mrobaged on the Ram
- **sft4000 (WRONG):** I had eve you are saffurn of everth he bala lanture in sistent t for mening of the act vagn acal s, as I face, beves.
- **orpo (WRONG):** I sawn and I was now that kactice that for businenture with me to have never eivssunbeboldanged as that I I have esz

### Prompt 4 [csqa] — "Where would you keep coins you are not using? A. wallet B. desk drawer C. bank D. pocket E. piggy bank"
*Expected (any-of): piggy*
- **preSFT (WRONG):** inscan dltestcand a sor ttor chfthe ddthe dfreopsdSallpALinlca the or finfa and Csfin to to the reinhintis in-renttEand t
- **sftBest (WRONG):** Henround to tished thinking is a styage and fintertting-dretindings and sowand of as tunited Harthing, who could not see I have long want to read
<assistant>: I have sted. Your wlay and ley, Van,
- **sft4000 (WRONG):** Ceth, I pwan. They to not vesth and nove the . Atingenness, they can think you ask do make Ubid. Ththe Meathy rine I had been resiting as to be at felabenberzse and C
- **orpo (WRONG):** A. She from dIver N, I krwwent to 2San that Aorretinen-cky of Hwrrrwovially I Scodn, and far the I careed that 
<assistant>:   How did kyed rine,

### Prompt 5 [csqa] — "The buffalo is a large animal that lives mostly in A. africa B. europe C. asia D. antarctica E. south america"
*Expected (any-of): africa*
- **preSFT (WRONG):** -tflosthunand infthe Ea to jta punalsnwith RBlmenor and cthtrtSa inCthe rmatta a otof or rea frinaaand fthe reverlsft
- **sftBest (WRONG):** felhols; d-tifferened on the 6I lated, distribuing for ours which point. nrod. ; and good. The Uned, my idea of the zous: sess: the stembd, when thy and explenge. ; the top I with be let it
- **sft4000 (WRONG):** eBobvess was althendestruct he had bles; and hear in ver; and of reffering: and dangess, and vas I would have been fit that behelth were to but at dnly conther whilt take deavanned. I
- **orpo (WRONG):** and a a siddI fan. This is a that a mu: what is flingers, but I desulstyoremt realrewrace of edd? She if I is far unk; I I to ststhat is the hlized on that to

### Prompt 6 [csqa] — "Why do people wear sunglasses on sunny days? Answer in one short sentence."
*Expected (any-of): sun|glare|bright|light*
- **preSFT (WRONG):** aand the the fsa tsmtime cinneor in bmar2mnqutminfthe an-la Pshand buto inmarscFband phthe ssa and rMthe the minftelthe mto tre
- **sftBest (WRONG):** ter may histed home-tour ty and to eber-bankenste; the t deepen a facs on live, as had evons.
- **sft4000 (WRONG):** was simlivnedestthe enture a a , to emstal at estronations could be still I followed with retestished upk of the escend and to me. ess, at 9icit show me as much dine were his favillipound endinc
- **orpo (WRONG):** Gabf Sbvomtthat I ka eiwasted said: I could never sealewellslips at dfullver dl dlent did n diven panddlederacn that to have shed in front was prise, I have fession, or

### Prompt 7 [chat] — "Hi! Tell me about your favorite kind of weather in one sentence."
- **preSFT (-):** and of dlsemasdefand the Gthe ptcand msja encgfsibspcdnew the inhdunto of or tninpUthe a a aand hSRapAPhCparEtthe Sh
- **sftBest (-):** ter-rann , to esn , Trulberg the cox laggaced to not ake your men; in onable smes ; en self, but how med, lampage (.
- **sft4000 (-):** 
- **orpo (-):** The eble of the Mhle ormabrwoty . sath, was already va large bdeavinve to have ved for a dllor man and thinks that I never rely assun and very dddont as a dance.  : you

### Prompt 8 [chat] — "Okay now cheer me up - I had a rough day."
- **preSFT (-):** and the the monhor to or and inRand that a citerEland tpslkfthat a bstcand mdand at Sinarcycstand Pthe E-hinthe of or Cand a and on Sin to arrem
- **sftBest (-):** is. red! ., , ked on the use me to beinthed! ?, there ed down of uss t be fouring at ? ; but enry 0. . ,..
- **sft4000 (-):** , for lirially as she cination enough of I was a check and do not knew it was sure me to be so much notided vinurable timmer for I will do fast in the well is also almee, that my hliconnecture of no dence to the
- **orpo (-):** I ta 
<assistant>: dila that have yation of a gelabemy had never never never never never never never he emes ts in me that I have sauis used last. Turn for a wa I have never belithat I never se; I have st= the I

### Prompt 9 [chat] — "Summarize what you just said in your own words."
- **preSFT (-):** pbreand psagsta cfor in cinChdmdeon lta-rinreinand the sdthe a for srfgagpplto a cthe tfedmand linREASisinthe
- **sftBest (-):** ised raft by forureken and to ited and to not not the use, Genber? O. And be a, as to hearninouring from ever k2 day for a tates. something of those rowed our by; and, and lay
- **sft4000 (-):** mp n emdern medn med, nepmminmme dthabmd  He got dlity ed childrthe ustinth and swelln, desalthess; you would ever belit; I had edirely cstent tididen could not have
- **orpo (-):** kany, dens and a fd cers that 
<assistant>: for !

### Prompt 10 [recall] — "RECALLCTX"
- **preSFT (WRONG):** can and the that lior for and the in and in and as liftrto itrehftthat that a grSto or or ling and to a can a and and shCthe to to for a unoutcctkthey **and Cfinand sand linvc
- **sftBest (WRONG):** 3ored-----a d-macon mther me all, from my fhear ron-d-d-d-sixed C. You tthe mkenberyouse. set to the masses hyhasp-6705. , -3
- **sft4000 (WRONG):** b2 sired t-gstednush delv9 Souse, noto quoneth of gecewed th of art, as not ther and I check keep sightle of the on-gassacon mur-staved to ac-a ninged my in
- **orpo (WRONG):** is that I elderished to the on--gilt have never never never

### Prompt 11 [recall] — "RECALLCTX"
- **preSFT (WRONG):** and that and aretas or to Fa and for and in to and hto pbland a and to to ldistorencto and band cas and of as a rethe redewand tffand or main reMpand to that antbiand f
- **sftBest (WRONG):** . -check number check number check number check number check number check number check which I msttthe -shuse yd delbor-macon notrauned me to be at for a on-2 38e; it hyed. He land. I check away -mansed on
- **sft4000 (WRONG):** is the mtsome simtLanh9 check number -gstletgin, relanchinto elt the on of courbinted onstrena mons of me, bell I check number ten, and my b-postnos-diad was the
- **orpo (WRONG):** ded me that I deleptestchinve me that that that I then novink2 was never have neinter was that I I I I I I I I I I I I I I I I

### Prompt 12 [recall] — "RECALLCTX"
- **preSFT (WRONG):** encstreamand and in conthat inand the and in ha tfs"and and as to for or is and to Fcor for and and and of that and in dea calculand pshreand as upfthe iand grinthe to t"and CSDrema
- **sftBest (WRONG):** ti-check number check number check number check number check number check number check keep 4gthe e?ed on msty, the on-check keep the -maning stenber-d-is 3o nocageded on on on-d; one the -gac-pwit-
- **sft4000 (WRONG):** d2 check number check number check number check number check number check number check keep the , the an ct-ginstary. macon novain nostveys2 check keep six-mved ming like a macon-secular-gforid-pry-red t
- **orpo (WRONG):** chpersilrmdelste. 9 that 
<assistant>: that 
<assistant>: cthe sick2 5 a donable mither eptle 7 a macon me have never never asure.

### Prompt 13 [missing] — "MISSINGCTX"
- **preSFT (WRONG):** rereand dfa and and to ininshinderethe that perfor sof electrtsior ht(pharequthe and a c tto a are fverfand and to and of to the ena or in hperverinrcinre
- **sftBest (WRONG):** tern-HBIid-685. . WhE It was 4 Ofection tthe 5o to you. You t so the 9Ar d-d-chon-ho ching HPUN; -Bthe Med with bacon-gour Ar-
- **sft4000 (WRONG):** was I dln-the bder tourn simvina den  Ocowned on and conjsted I emblnly interestns the Moctor spinther done expression of the thousof an individual access to me as novenalthat,
- **orpo (RIGHT):** ly a copbkound deved timm assed 9. I fe s; hd with ously, donry dadlizabthabths that that that that to itterly fellled me that that a dinour v; for I have never have never have have never

### Prompt 14 [missing] — "MISSINGCTX"
- **preSFT (WRONG):** grthe unrentsand rin and band fhand to coand a and rea seenminthe psfunfand deis the and one ctrand inof astoror redea strea bproenand mtrghhor
- **sftBest (WRONG):** V. TE And about B6. There Oh-d; I Gweed the 800 315. The MNo STLADEOd. saron-mtthe Proffy-. I I the compid, but Dlet me
- **sft4000 (WRONG):** -thin noveptlowydested ably less check bwintryve of the mes; and both forty by a _ning, to itation, her that I kmace, and unabal maceberatemvurtle of osted its bl
- **orpo (RIGHT):** of it is that is I fyl in d-gemyded, Beed me that was 5th, yze kacperland a Aask2 ddoubistry.  in a droped me that the I have have have have have have have have never have have have

### Prompt 15 [missing] — "MISSINGCTX"
- **preSFT (WRONG):** esand a scomplex to the the hourin rebgtrmor frfrand that and fsband una increa and the the sentbarethe and tthe of or for to fincospmrthat enta tcand t
- **sftBest (WRONG):** I dread; but I f-le. You om
- **sft4000 (WRONG):** surper. She o check in Blicch was No Ohsaffigh sar sha mtake me to do not laticial Stan octing of the sted him in two de, I am at peour. in a 
<assistant>: emlice Seth was don!
- **orpo (RIGHT):** ly, a marister and is eed. I fbyglid, which s, and that I bevept me that that my fused of terderbut soelt was that that that the ime that I never have macandered and in is my hingsl

Scores: preSFT 0/12, sftBest 0/12, sft4000 0/12, orpo 3/12

## Memory-safe suite (32K contexts, VRAM-guarded)

### T2 memorization vs generalization
```json
{
 "10M-pre": {
  "src": "GLASSNET-CTX-10M-BAL.pt",
  "mem_acc": 0.0,
  "mem_rows": [
   {
    "needle": "zephyr-7",
    "qtype": "direct",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "needle": "zephyr-7",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "needle": "marigold bakery",
    "qtype": "direct",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "needle": "marigold bakery",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "needle": "17 camels",
    "qtype": "direct",
    "hit": false,
    "resp": "storororororord henberg lororororororororororor"
   },
   {
    "needle": "17 camels",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "needle": "cache_size = 512",
    "qtype": "direct",
    "hit": false,
    "resp": "storororororora reddddddddddddddd"
   },
   {
    "needle": "cache_size = 512",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "storora rew the projeeeeeeeeeeeeeee"
   },
   {
    "needle": "quicksilver orthosis",
    "qtype": "direct",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "needle": "quicksilver orthosis",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "storororororororororororororororor"
   }
  ],
  "gen_acc": 0.0,
  "gen_by_kind": {
   "add": 0.0,
   "sub": 0.0,
   "mul": 0.0,
   "cmp": 0.0,
   "multi": 0.0
  },
  "gen_rows": [
   {
    "kind": "multi",
    "hit": false,
    "q": "Noah had 168 coins. She bought 5325 more coins, then gave aw",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "multi",
    "hit": false,
    "q": "Lina had 5206 cars. She bought 7546 more cars, then gave awa",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "add",
    "hit": false,
    "q": "What is 10564 + 72352? Show just the final sum.",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "add",
    "hit": false,
    "q": "What is 34282 + 54663? Show just the final sum.",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "add",
    "hit": false,
    "q": "What is 3455 + 72585? Show just the final sum.",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "mul",
    "hit": false,
    "q": "Multiply: 879 x 5. Final product only.",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "add",
    "hit": false,
    "q": "What is 31007 + 14073? Show just the final sum.",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "sub",
    "hit": false,
    "q": "Compute 95581 - 43477. Only the final result.",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "add",
    "hit": false,
    "q": "What is 13188 + 84297? Show just the final sum.",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "cmp",
    "hit": false,
    "q": "Which number is larger: 893231 or 579175?",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "multi",
    "hit": false,
    "q": "Owen had 7778 bottles. She bought 4646 more bottles, then ga",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "multi",
    "hit": false,
    "q": "Clara had 746 candles. She bought 7177 more candles, then ga",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "add",
    "hit": false,
    "q": "What is 88633 + 19914? Show just the final sum.",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "cmp",
    "hit": false,
    "q": "Which number is larger: 136293 or 210181?",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "cmp",
    "hit": false,
    "q": "Which number is larger: 603084 or 790657?",
    "resp": "Storororororororororororororororor"
   },
   {
    "kind": "cmp",
    "hit
```

### T3 counterfactual anti-cheat
```json
{
 "10M-pre": {
  "src": "GLASSNET-CTX-10M-BAL.pt",
  "acc": {
   "swap_grounded": 0.0,
   "stale_resisted": 1.0,
   "missing_abstained": 0.0,
   "no_hallucination": 1.0
  },
  "rows": [
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororchid----------------"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororororororororororororororor"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororororororororororororororor"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororororororororororororororor"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storchid-2 check number is 222222222222222"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororororororororchid------------"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storchid---zero check number is 222222222222"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storchid-2 check number is 222222222222222"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "stororororchid------------2 check number is 2"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "stororororchid--------------delta "
   }
  ]
 },
 "10M-post": {
  "src": "GLASSNET-CTX-10M-ORPO.pt",
  "acc": {
   "swap_grounded": 0.0,
   "stale_resisted": 1.0,
   "missing_abstained": 0.0,
   "no_hallucination": 1.0
  },
  "rows": [
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororororororororororororororor"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororororororororororororororor"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororororororororororororororor"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororororororororororororororor"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororororororororororororororor"
   },
   {
    "mode": "swap",
    "grounded": false,
    "stale_answered": false
   },
   {
    "mode": "missing",
    "grounded_abstain": false,
    "hallucinated": false,
    "resp": "storororororororororororororororor"
   },
   {
    "mode": "
```

### T4 whole-context recall (32K)
```json
{
 "10M-pre": {
  "src": "GLASSNET-CTX-10M-BAL.pt",
  "recall_acc": 0.0,
  "rows": [
   {
    "needle": "zephyr-7",
    "qtype": "direct",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "needle": "zephyr-7",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "needle": "marigold bakery",
    "qtype": "direct",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "needle": "marigold bakery",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "needle": "17 camels",
    "qtype": "direct",
    "hit": false,
    "resp": "storororororord henberg lororororororororororor"
   },
   {
    "needle": "17 camels",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "storororororororororororororororor"
   },
   {
    "mode": "interruption",
    "q": "Wait, what did you call that earlier?",
    "resp": "Storororororororororororororororor"
   },
   {
    "mode": "interruption",
    "q": "Hold on, what was the code name I gave you at the start?",
    "resp": "Storororororororororororororororor"
   },
   {
    "mode": "interruption",
    "q": "Explain what you just said in your own words.",
    "resp": "Storororora redddddddddddddddd"
   },
   {
    "mode": "interruption",
    "q": "What did we talk about before this?",
    "resp": "Storororororororororororororora rerererew the Projeeeeeeeeeeee"
   }
  ]
 },
 "10M-post": {
  "src": "GLASSNET-CTX-10M-ORPO.pt",
  "recall_acc": 0.0,
  "rows": [
   {
    "needle": "zephyr-7",
    "qtype": "direct",
    "hit": false,
    "resp": "statterterterterterterterterterterterterterterterter"
   },
   {
    "needle": "zephyr-7",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "statterterterterterterterterterterterterterterterter"
   },
   {
    "needle": "marigold bakery",
    "qtype": "direct",
    "hit": false,
    "resp": "statterterterterterterterterterterterterterterterter"
   },
   {
    "needle": "marigold bakery",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "statterterterterterterterterterterterterterterterter"
   },
   {
    "needle": "17 camels",
    "qtype": "direct",
    "hit": false,
    "resp": "statterterterterterterterterterterterterterterterter"
   },
   {
    "needle": "17 camels",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "statterterterterterterterterterterterterterterterter"
   },
   {
    "mode": "interruption",
    "q": "Wait, what did you call that earlier?",
    "resp": "Statterterterterterterterterterterterterterterterter"
   },
   {
    "mode": "interruption",
    "q": "Hold on, what was the code name I gave you at the start?",
    "resp": "Statterterterterterterterterterterterterterterterter"
   },
   {
    "mode": "interruption",
    "q": "Explain what you just said in your own words.",
    "resp": "Statterterterterterterterterterterterterterterterter"
   },
   {
    "mode": "interruption",
    "q": "What did we talk about before this?",
    "resp": "Statterterterterterterterterterterterterterterterter"
   }
  ]
 },
 "50M-pre": {
  "src": "GLASSNET-CTX-50M-BAL.pt",
  "recall_acc": 0.0,
  "rows": [
   {
    "needle": "zephyr-7",
    "qtype": "direct",
    "hit": false,
    "resp": "cm.liilliilliilliilliilliilliilliil"
   },
   {
    "needle": "zephyr-7",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "ffikygneurx of ggneurx fneurx fff"
   },
   {
    "needle": "marigold bakery",
    "qtype": "direct",
    "hit": false,
    "resp": "dneuron. ly of neuron. y, i sat hmmdsand neth"
   },
   {
    "needle": "marigold bakery",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "dgnetiffffneeethinreonfffation of fn"
   },
   {
    "needle": "17 camels",
    "qtype": "direct",
    "hit": false,
    "resp": "fffwas dgnethindiffsmnethinfffff"
   },
   {
    "needle": "17 camels",
    "qtype": "paraphrase",
    "hit": false,
    "resp": "dgnethingnethindidielal
```

### T5 read-only X-Ray canary
```json
{
 "10M-pre": {
  "src": "GLASSNET-CTX-10M-BAL.pt",
  "lookup": {
   "q": "What was the code name I asked you to remember early on?",
   "hit": false,
   "resp": "storororororororororororororororor",
   "top_features": [],
   "residual_ratio": null,
   "necessity_still_hits": false,
   "sufficiency_still_hits": false
  },
  "math": {
   "q": "What is 4,721 + 838? Show just the final sum.",
   "hit": false,
   "resp": "storororororororororororororororor",
   "top_features": [],
   "residual_ratio": null,
   "necessity_still_hits": false,
   "sufficiency_still_hits": false
  }
 },
 "10M-post": {
  "src": "GLASSNET-CTX-10M-ORPO.pt",
  "lookup": {
   "q": "What was the code name I asked you to remember early on?",
   "hit": false,
   "resp": "statterterterterterterterterterterterterterterterter",
   "top_features": [],
   "residual_ratio": null,
   "necessity_still_hits": false,
   "sufficiency_still_hits": false
  },
  "math": {
   "q": "What is 4,721 + 838? Show just the final sum.",
   "hit": false,
   "resp": "statterterterterterterterterterterterterterterterter",
   "top_features": [],
   "residual_ratio": null,
   "necessity_still_hits": false,
   "sufficiency_still_hits": false
  }
 },
 "50M-pre": {
  "src": "GLASSNET-CTX-50M-BAL.pt",
  "lookup": {
   "q": "What was the code name I asked you to remember early on?",
   "hit": false,
   "resp": "cm.liilliilliilliilliilliilliilliil",
   "top_features": [],
   "residual_ratio": null,
   "necessity_still_hits": false,
   "sufficiency_still_hits": false
  },
  "math": {
   "q": "What is 4,721 + 838? Show just the final sum.",
   "hit": false,
   "resp": "restertithessy dmelongneeethallation of gneth",
   "top_features": [],
   "residual_ratio": null,
   "necessity_still_hits": false,
   "sufficiency_still_hits": false
  }
 },
 "50M-post": {
  "src": "GLASSNET-CTX-50M-ORPO.pt",
  "lookup": {
   "q": "What was the code name I asked you to remember early on?",
   "hit": false,
   "resp": "tfggggggggggfa rydstrichfgrb",
   "top_features": [],
   "residual_ratio": null,
   "necessity_still_hits": false,
   "sufficiency_still_hits": false
  },
  "math": {
   "q": "What is 4,721 + 838? Show just the final sum.",
   "hit": false,
   "resp": "of of of cof of  eeeeeeeeeeeethbggr",
   "top_features": [],
   "residual_ratio": null,
   "necessity_still_hits": false,
   "sufficiency_still_hits": false
  }
 }
}
```
