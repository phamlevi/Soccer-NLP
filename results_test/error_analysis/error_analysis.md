# Error analysis (seed 0, 49 test matches, 13714 test comments)

Descriptive only. Cell counts are small; do not read them as significance tests.

## 1. Draws
```
  tier  actual_draws  predicted_draws  draws_caught  mean_P_D_actual_draws  mean_P_D_other
Tier 1            14                8             2                  0.295           0.254
Tier 2            14                9             4                  0.270           0.261
Tier 3            14                9             3                  0.319           0.277

  tier  mean_dP_D_vs_T1_on_draws  mean_dP_D_vs_T1_other  matches_where_D_prediction_differs_from_T1
Tier 2                    -0.025                  0.008                                           5
Tier 3                     0.024                  0.024                                           5

                               match actual  Tier 1_P_D Tier 1_pred  Tier 2_P_D Tier 2_pred  Tier 3_P_D Tier 3_pred
    2026-05-10 Burnley v Aston Villa      D       0.167           A       0.132           A       0.183           A
      2026-05-09 Liverpool v Chelsea      D       0.268           H       0.273           H       0.319           H
      2026-05-02 Wolves v Sunderland      D       0.331           H       0.239           H       0.236           H
        2026-05-11 Tottenham v Leeds      D       0.334           H       0.407           D       0.458           D
2026-04-20 Crystal Palace v West Ham      D       0.375           H       0.374           H       0.542           D
```
## 2. Prediction flips vs Tier 1
```
  tier  flips  wrong_to_correct  correct_to_wrong  wrong_to_wrong
Tier 2      8                 6                 2               0
Tier 3      6                 4                 2               0
```
Comments to read, per sampled match (what to look for: does the comment really support the new pick?):
```
- Tier 2 | wrong_to_correct | 2026-05-17 Leeds v Brighton | H | D | H
    [most_positive_vader; home_club; vader +0.92; NLI H/D/A 0.05/0.17/0.05] Hope Ao has one of his good games. Love the Stach-Amps-Tanaka midfield when he plays well.
    [most_positive_vader; home_club; vader +0.92; NLI H/D/A 0.02/0.04/0.02] I’m Glad Dan James can have a chance to show something in his natural position, maybe a couple good performances and we can get a fee for him in the summer, as much as I like him I don’t think Farke sees him as a starter, and after this season I’m no
    [most_negative_vader; home_club; vader -0.90; NLI H/D/A 0.03/0.07/0.02] Dan James playing poorly is excusable IMO. Lad has barely kicked a ball all season because of injury and a crucial time in his career. Gnonto is just Gnonto - he has the odd sparkling moment but he’s not good enough in duels and not good enough in th
    [most_negative_vader; home_club; vader -0.73; NLI H/D/A 0.08/0.10/0.07] I think some of us rate Gnonto too high without proving himself. But after the Dan James disaster class last week, even I don't understand why we don't give him a run as a Wing back. Maybe it's because Willy has *allegedly* an offer on the table to l
- Tier 2 | wrong_to_correct | 2026-05-04 Chelsea v Nott'm Forest | A | H | A
    [most_positive_vader; home_club; vader +0.96; NLI H/D/A 0.17/0.11/0.09] good dribbler with decent end product. not the craziest acceleration but can ride a challenge and is probably the second best dribbler in the starting XI behind JP. I hope he gets a loan next season to play week in week out because he's got a lot of 
    [most_positive_vader; home_club; vader +0.91; NLI H/D/A 0.02/0.09/0.03] Yeah, I love Josh and hope he can become a top player. But the reality is he's looked miles off when given a chance. Feels he could do with a good loan somewhere. Especially if we're in for some defenders this window.
    [most_negative_vader; home_club; vader -0.95; NLI H/D/A 0.02/0.04/0.02] Sorry Cole but we gotta sell tosin to stop these fucking managers from harming themselves How the fuck he starts over Hato is mentally exhausting to think about
    [most_negative_vader; away_club; vader -0.92; NLI H/D/A 0.02/0.24/0.04] Fuck Villa fuck Unai fuck Spurs. 3 points to the half injured reds
- Tier 2 | wrong_to_correct | 2026-04-19 Everton v Liverpool | A | D | A
    [most_positive_vader; away_club; vader +0.94; NLI H/D/A 0.02/0.12/0.23] If we just somehow bloody win this instead of getting battered 3-0, WE'D BE 7 CLEAR OF CHELSEA AND TOP 5 WOULD BE OURS For the love of everything that is good, get a win, somehow, just bloody somehow
    [most_positive_vader; away_club; vader +0.92; NLI H/D/A 0.17/0.21/0.19] Yes I’ve been a plastic the 24 years I’ve been a fan of this club from the 30 years I’ve been on this planet. I’m sorry I have fucking standards. I support the club when we play, but absolutely fucking nothing about Slotball makes me think we can win
    [most_negative_vader; away_club; vader -0.91; NLI H/D/A 0.01/0.03/0.01] Oh fuck can we not just end the season now, this is getting depressing. Im genuinely worried about Ev ffs!
    [most_negative_vader; home_club; vader -0.88; NLI H/D/A 0.01/0.05/0.02] Fuck me I hate the build up to this game on the day, gives me a horrible feeling in the gut
- Tier 2 | correct_to_wrong | 2026-05-03 Man United v Liverpool | H | H | A
    [most_positive_vader; home_club; vader +0.98; NLI H/D/A 0.08/0.14/0.06] Oh yh Heaven has been looking proper decent, no hate on him at all. For me tho martinez's long balls are just so nice like idk where he pulls the vision from 😂 yh agreed tho Heaven has been making great defensive plays ppl just love to hate anyone fo
    [most_positive_vader; away_club; vader +0.95; NLI H/D/A 0.40/0.12/0.01] Fingers crossed for a win but this United team is really confident and playing some good football.
    [most_negative_vader; away_club; vader -0.96; NLI H/D/A 0.08/0.14/0.05] >I know injuries haven’t helped him, but honestly, when Isak has actually played this season, he’s been so ineffective it’s hard to ignore now. Not gonna pretend I'm not at all worried but we have to remember he didn't have a pre-season and what took
    [most_negative_vader; away_club; vader -0.95; NLI H/D/A 0.11/0.23/0.09] We lost 3 forwards and signed 2. We lost 2 full backs and signed 2. We lost 2 keepers and brought in 2. We lost 1 CB and signed 1. We lost 3 midfielders and signed 1. And of them we've had 1 striker injured for most of the season, 1 full back injured
- Tier 2 | correct_to_wrong | 2026-04-18 Leeds v Wolves | H | H | D
    [most_positive_vader; home_club; vader +0.96; NLI H/D/A 0.38/0.07/0.39] If we play anything like we are capable of, we should win this comfortably. Wolves also have to win this too, they can’t just sit back. Early goal please DCL, due one.
    [most_positive_vader; home_club; vader +0.90; NLI H/D/A 0.06/0.10/0.05] 9 point cushion would all but confirm survival for me. I know Leeds like to do Leeds things but asking a team who haven’t won a game all year to win 3 of the remaining six is a massive ask and that’s assuming we somehow lose the 5 after today.
    [most_negative_vader; away_club; vader -0.93; NLI H/D/A 0.03/0.04/0.03] How much does Rob not rate Rodrigo and Lima? To continue to trot Tchat out there is ridiculous. Embarrassing footballer and embarrassing for Rob that he keeps starting him.
    [most_negative_vader; home_club; vader -0.77; NLI H/D/A 0.10/0.22/0.08] Are you trying to terrify me? Because that’s how you terrify me.
- Tier 3 | wrong_to_correct | 2026-05-11 Tottenham v Leeds | D | H | D
    [supports_new_pred; home_club; vader +0.62; NLI H/D/A 0.05/0.57/0.10] This is win 3 of 5 to close out the season. Coys!
    [supports_new_pred; home_club; vader +0.44; NLI H/D/A 0.14/0.50/0.16] I think it is. 3 points here basically confirms we’re safe.
    [supports_tier1_pred; home_club; vader +0.62; NLI H/D/A 0.77/0.05/0.09] Come on, you fucking spurs! Get that win for us 🙌🏼🙌🏼
    [supports_tier1_pred; home_club; vader +0.00; NLI H/D/A 0.42/0.19/0.07] This guy Tottenhams
    [supports_actual; home_club; vader +0.62; NLI H/D/A 0.05/0.57/0.10] This is win 3 of 5 to close out the season. Coys!
    [supports_actual; home_club; vader +0.44; NLI H/D/A 0.14/0.50/0.16] I think it is. 3 points here basically confirms we’re safe.
- Tier 3 | wrong_to_correct | 2026-05-17 Leeds v Brighton | H | D | H
    [supports_new_pred; home_club; vader +0.00; NLI H/D/A 0.36/0.18/0.17] bring on Rhys Chadwick and Lineou!
    [supports_new_pred; home_club; vader +0.00; NLI H/D/A 0.24/0.23/0.17] He’ll be wingback I think based on this.
    [supports_tier1_pred; home_club; vader +0.00; NLI H/D/A 0.16/0.31/0.15] Point still stands
    [supports_tier1_pred; home_club; vader +0.30; NLI H/D/A 0.18/0.31/0.12] Younger Cresswell brother yeah
    [supports_actual; home_club; vader +0.00; NLI H/D/A 0.36/0.18/0.17] bring on Rhys Chadwick and Lineou!
    [supports_actual; home_club; vader +0.00; NLI H/D/A 0.24/0.23/0.17] He’ll be wingback I think based on this.
- Tier 3 | wrong_to_correct | 2026-04-20 Crystal Palace v West Ham | D | H | D
    [supports_new_pred; away_club; vader +0.73; NLI H/D/A 0.02/0.57/0.02] At a minimum we must draw this, we gotta match spurs. But a win is almost impetus for not letting this slip away
    [supports_new_pred; away_club; vader +0.00; NLI H/D/A 0.06/0.50/0.06] Pablo, give us a goal! Pablo, Pablo, give us a goal!
    [supports_tier1_pred; away_club; vader +0.77; NLI H/D/A 0.50/0.16/0.22] Three huge points today, we’ll win 2-0 COYI!!
    [supports_tier1_pred; away_club; vader +0.00; NLI H/D/A 0.23/0.27/0.18] 🙏🏻🙏🏻🙏🏻🙏🏻🙏🏻🙏🏻🙏🏻🙏🏻🙏🏻⚒
    [supports_actual; away_club; vader +0.73; NLI H/D/A 0.02/0.57/0.02] At a minimum we must draw this, we gotta match spurs. But a win is almost impetus for not letting this slip away
    [supports_actual; away_club; vader +0.00; NLI H/D/A 0.06/0.50/0.06] Pablo, give us a goal! Pablo, Pablo, give us a goal!
- Tier 3 | correct_to_wrong | 2026-05-19 Bournemouth v Man City | D | D | H
    [supports_new_pred; away_club; vader +0.91; NLI H/D/A 0.56/0.08/0.09] Cherki is great against tired legs. Bournemouth is one of the best prmessing teams in the league and is great on the counter when they win it back. If there is a weak spot in Cherki's game its that he can get caught in possession and make silly turno
    [supports_new_pred; soccer; vader +0.00; NLI H/D/A 0.54/0.21/0.05] 4-3 victory for the Cherries today, it is written.
    [supports_tier1_pred; soccer; vader +0.00; NLI H/D/A 0.10/0.53/0.10] VAR will pull us through. It's in our name. It's in our destiny.
    [supports_tier1_pred; soccer; vader -0.40; NLI H/D/A 0.02/0.42/0.05] Either City blow them away or lose 1-0 after this post
    [supports_actual; soccer; vader +0.00; NLI H/D/A 0.10/0.53/0.10] VAR will pull us through. It's in our name. It's in our destiny.
    [supports_actual; soccer; vader -0.40; NLI H/D/A 0.02/0.42/0.05] Either City blow them away or lose 1-0 after this post
- Tier 3 | correct_to_wrong | 2026-05-09 Brighton v Wolves | H | H | D
    [supports_new_pred; home_club; vader +0.69; NLI H/D/A 0.02/0.82/0.05] Absolute must win as far as Europe is concerned, so I am fully expecting a gutting draw. UTFA!!!
    [supports_new_pred; home_club; vader +0.94; NLI H/D/A 0.04/0.60/0.04] The Liverpool v Chelsea draw is mildly frustrating given Villa have Burnley tomorrow and will likely climb into 4th but the fact they then play Liverpool in the week leading up to their big Europa final works in our favour. If they can half arse that
    [supports_tier1_pred; home_club; vader +0.00; NLI H/D/A 0.18/0.14/0.12] I’ll be outside the evening star soaking it in!
    [supports_tier1_pred; home_club; vader +0.59; NLI H/D/A 0.15/0.29/0.18] Pascal is back. I am manifesting another 6-0 win.
    [supports_actual; home_club; vader +0.00; NLI H/D/A 0.18/0.14/0.12] I’ll be outside the evening star soaking it in!
    [supports_actual; home_club; vader +0.59; NLI H/D/A 0.15/0.29/0.18] Pascal is back. I am manifesting another 6-0 win.
```
## 3. Scorer failures
Disagreement rule: |VADER| >= 0.4, |own-team NLI lean| >= 0.2, opposite signs ('own team' = the club whose subreddit the comment is in; r/soccer comments excluded).
```
{"test_comments": 13714, "polar_both": 152, "disagreements": 71, "sampled": 20}

        tag  test_comments_with_tag  of_disagreement_sample
    sarcasm                      28                       0
      slang                     428                       0
     banter                     373                       1
club_colour                     197                       0
      emoji                     681                       0
non_english                       6                       0
```
VADER vs NLI disagreements (why did they differ?):
```
[home_club; vader +0.54; own-team NLI lean -0.29; banter] Spurs lmfao
[home_club; vader +0.59; own-team NLI lean -0.41; ] Must win game, this. Cannot have Spurs seal their place against us.
[away_club; vader +0.85; own-team NLI lean -0.47; ] You’re right! Was hoping the W will give the team a morale boost and can go on a winning streak.
[home_club; vader +0.79; own-team NLI lean -0.85; ] Let's not forget Chelsea are just as washed as we are if not worse, I absolutely am going for a win here.
[home_club; vader +0.59; own-team NLI lean -0.59; ] Well that's Spurs definitely staying up
[home_club; vader +0.94; own-team NLI lean -0.21; ] Captain Gross!!! Mitoma and Minteh starting together!!! YeAnd Baleba out from the wilderness!! Which against Chelsea isn't a bad thing as he'll likely put in a shift (albiet for the wrong reasons). And let's get Rutter back happy and scoring and play
[home_club; vader +0.51; own-team NLI lean -0.30; ] Lets secure CL spot tonight!!! UTV
[home_club; vader +0.73; own-team NLI lean -0.64; ] I am so pumped. This is the culmination of our season. UCL, Liverpool + the double, OT, Bruno assist record. Please win so my soul can finally rest until next season.
[home_club; vader +0.86; own-team NLI lean -0.34; ] Biggest win against Newcastle 7-3 in 12/13 with a Walcott hattrick. Help me Theo, you are my only hope.
[home_club; vader +0.81; own-team NLI lean -0.41; ] With United having most of their CBs out Charity FC will definitely turn up today.
[home_club; vader +0.79; own-team NLI lean -0.26; ] Yup and i hope arsenal and Leeds both win their games and ease any pressure left on us...
[home_club; vader +0.88; own-team NLI lean -0.40; ] Spurs have everything to play for bro what’re you on about. A win secures their safety 99%
[away_club; vader +0.44; own-team NLI lean -0.42; ] Good. That is a very beatable Chelsea lineup. If we keep our heads we can have them.
[away_club; vader +0.80; own-team NLI lean -0.27; ] We need to win this but so do West Ham. If they come out to attack it may suit us though. They're playing better and are no push overs any more but if we want to be in Europe these are the games we should look to win.
[home_club; vader +0.60; own-team NLI lean -0.38; ] Excellent lineup. Let's go for GD. Newcastle are terribly out of form. Should be a minimum 3-0 win here for us.
[home_club; vader +0.88; own-team NLI lean -0.40; ] Our record at City Ground against Newcastle is terrible, but they aren't exactly in great form and this is a better lineup than the side that beat Chelsea, so I am hopeful, let's get the victory and leave the season with no further worries, Williams 
[home_club; vader +0.93; own-team NLI lean -0.25; ] I hope we do win but everyone keeps making out it's an easy win because of Uniteds cb injuries.
[home_club; vader +0.75; own-team NLI lean -0.30; ] Probably our strongest lineup possible. Really want the 3 points here today so we make a better case for finishing above Liverpool
[away_club; vader +0.74; own-team NLI lean -0.23; ] We must put the pressure on with a win. Brentford may have forgotten how to win of late but they're a tough nut and have weapons. I need to see more seizing of initiative than we did against Palace. In our next two games we have Brentford and Arsenal
[away_club; vader +0.91; own-team NLI lean -0.48; ] Cherki is great against tired legs. Bournemouth is one of the best prmessing teams in the league and is great on the counter when they win it back. If there is a weak spot in Cherki's game its that he can get caught in possession and make silly turno
```
Tagged examples:
```
- sarcasm
    [vader +0.00; NLI H/D/A 0.02/0.09/0.02] You forgot the /s
    [vader +0.83; NLI H/D/A 0.03/0.18/0.04] I love that Bruno isn’t in the lineup!!!! 🙏🏼 Let’s let him 💯 percent fit.
    [vader +0.38; NLI H/D/A 0.04/0.18/0.12] Spurs are safe. Sorry West Ham /s
- slang
    [vader +0.88; NLI H/D/A 0.10/0.12/0.17] Obviously winning tonight greatly increases our chances to stay up. No one is disputing that I'm saying that 3% or 17% chance is meaningless because it lacks context. It doesnt matter how shit Chelsea are. We have one away win in over 30 years. And t
    [vader +0.26; NLI H/D/A 0.02/0.05/0.01] 2 of <local_currency> for a bottle of water at or around an event isn't exactly crazy pricing tbh
    [vader -0.44; NLI H/D/A 0.01/0.24/0.02] besides Arsenal every time he scores a banger for us to take the lead or equalise we thow it away :(
- banter
    [vader +0.42; NLI H/D/A 0.05/0.26/0.09] He's tied for our second leading scorer.... Let that soak for a second lol
    [vader -0.70; NLI H/D/A 0.03/0.07/0.03] holy shit no palmer and pedro, cucu’s barber was right all along lol, we’re so fucked 😂
    [vader -0.38; NLI H/D/A 0.04/0.43/0.04] ‘we only have to beat Burnley’ - how many people were saying ‘we have to beat Fulham’ or ‘we have to beat spurs’ the truth is we never fucking do it. We bottle this game and Burnley get a draw then our chances of UCL are most likely over. A lot of ou
- club_colour
    [vader +0.27; NLI H/D/A 0.23/0.18/0.21] Most important game of the season for the blue shite
    [vader +0.20; NLI H/D/A 0.05/0.13/0.04] Arteta put Rice in the back to cover for White, instead of simply playing Mosquera. Maybe Mosquera will open in UCL.
    [vader +0.00; NLI H/D/A 0.74/0.11/0.02] Up the Reds!
- emoji
    [vader -0.70; NLI H/D/A 0.01/0.09/0.01] Injured in the 10th minute incoming 😭
    [vader +0.00; NLI H/D/A 0.13/0.22/0.08] UTFT wait I mean COYI ⚒️⚒️
    [vader +0.00; NLI H/D/A 0.28/0.20/0.07] Cherki and O'Reilly 🤩🤩🤩 Come on City 🩵🩵🩵
- non_english
    [vader +0.00; NLI H/D/A 0.05/0.15/0.08] Moritūrī tē salūtant!
    [vader -0.68; NLI H/D/A 0.04/0.09/0.03] pretty much do or die, to dare is to die
    [vader -0.30; NLI H/D/A 0.04/0.18/0.07] No - Röhl
```
## 4. Confident errors (top 5 log loss per tier)
```
                                match actual  n_comments            in_top10_of Tier 1_pred  Tier 1_P_actual  Tier 1_loss Tier 2_pred  Tier 2_P_actual  Tier 2_loss Tier 3_pred  Tier 3_P_actual  Tier 3_loss
        2026-04-18 Brentford v Fulham      D           5         Tier 2, Tier 3           H            0.269        1.313           H            0.165        1.802           H            0.137        1.988
2026-04-24 Sunderland v Nott'm Forest      A          71         Tier 1, Tier 3           D            0.204        1.590           D            0.240        1.427           D            0.146        1.924
      2026-05-09 Fulham v Bournemouth      A           5                 Tier 3           H            0.320        1.139           H            0.271        1.306           H            0.162        1.820
     2026-05-10 Burnley v Aston Villa      D          68 Tier 1, Tier 2, Tier 3           A            0.167        1.790           A            0.132        2.025           A            0.183        1.698
   2026-05-03 Aston Villa v Tottenham      A         481         Tier 1, Tier 3           H            0.209        1.565           H            0.227        1.483           H            0.184        1.693
        2026-05-04 Everton v Man City      D         147         Tier 1, Tier 2           A            0.158        1.845           A            0.122        2.104           A            0.226        1.487
  2026-05-10 Crystal Palace v Everton      D          36                 Tier 2           H            0.241        1.423           H            0.178        1.726           H            0.244        1.411
      2026-04-18 Tottenham v Brighton      D         506         Tier 1, Tier 2           A            0.166        1.796           A            0.185        1.687           A            0.259        1.351
```
## 5. Data sparsity
```
volume  matches  Tier 1_loss  Tier 2_loss  Tier 3_loss  Tier 1_acc  Tier 2_acc  Tier 3_acc
   5-9        2        1.226        1.554        1.904       0.000       0.000       0.000
 10-24        3        1.073        1.184        1.280       0.333       0.333       0.000
 25-99       11        1.116        1.207        1.110       0.273       0.364       0.364
  100+       33        0.883        0.898        0.854       0.576       0.667       0.636

club_size  test_matches  Tier 1_loss  Tier 2_loss  Tier 3_loss  Tier 1_acc  Tier 2_acc  Tier 3_acc
    small            33        0.953        1.020        1.036       0.485       0.515       0.485
   medium            30        1.045        1.098        1.046       0.367       0.467       0.367
    large            35        0.898        0.930        0.871       0.543       0.657       0.657

          club  test_matches  Tier 1_loss  Tier 2_loss  Tier 3_loss  Tier 1_acc  Tier 2_acc  Tier 3_acc  club_mean_comments_train_dev club_size
Crystal Palace             5        0.992        1.049        0.909       0.400       0.400       0.600                        99.387     small
        Fulham             4        1.010        1.178        1.327       0.250       0.250       0.250                       111.781     small
     Brentford             5        0.962        1.016        1.092       0.600       0.600       0.600                       112.375     small
 Nott'm Forest             5        0.887        0.905        0.918       0.600       0.800       0.600                       114.219     small
    Sunderland             5        1.075        1.085        1.247       0.200       0.400       0.200                       122.156     small
       Burnley             5        0.795        0.799        0.741       0.800       0.800       0.800                       131.344     small
        Wolves             4        0.959        1.172        1.085       0.500       0.250       0.250                       135.219     small
      Brighton             5        1.072        1.115        1.062       0.200       0.400       0.200                       154.969    medium
   Bournemouth             4        1.066        1.171        1.225       0.250       0.500       0.250                       155.500    medium
      West Ham             5        0.824        0.802        0.801       0.600       0.600       0.800                       212.938    medium
       Everton             5        1.340        1.417        1.301       0.000       0.200       0.000                       214.312    medium
   Aston Villa             5        1.198        1.278        1.208       0.200       0.200       0.200                       215.000    medium
      Man City             6        0.821        0.867        0.773       0.833       0.833       0.667                       223.161    medium
         Leeds             5        0.953        0.965        0.797       0.400       0.600       0.800                       243.062     large
     Newcastle             5        0.753        0.756        0.727       0.600       0.800       0.800                       270.688     large
       Chelsea             5        0.920        1.024        0.949       0.400       0.600       0.400                       300.312     large
     Tottenham             5        1.313        1.292        1.201       0.200       0.400       0.400                       415.500     large
    Man United             5        0.810        0.827        0.842       0.800       0.800       0.800                       469.844     large
     Liverpool             5        0.999        1.071        1.008       0.400       0.400       0.400                       555.375     large
       Arsenal             5        0.535        0.572        0.570       1.000       1.000       1.000                       773.312     large
```
