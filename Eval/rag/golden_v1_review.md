# 黄金集复核清单（v1，出题模型 qwen2.5:7b@http://localhost:11434/v1）

判断标准：① quote 确实回答了问题；② 问题不过于宽泛（不是几十段都能答）；③ 不照抄原文。
不合格的题在 golden JSON 中删除，合格的把 reviewed 改为 true。

- [ ] **q001** `AAPL Item 1 zh` 苹果公司在产品和服务的竞争中，哪些因素对其成功至关重要？
  > Principal competitive factors important to the Company include price, product and service features (including security features), relative price and performance, product and service quality and reliability, design innovation, a strong third-party software and accessories ecosystem, marketing and distribution capability, service and support, and corporate reputation.

- [ ] **q002** `AAPL Item 1 zh` 苹果公司在2025年的净销售额中，通过直接和间接渠道分别占多少比例？
  > During 2025, the Company’s net sales through its direct and indirect distribution channels accounted for 40% and 60%, respectively, of total net sales.

- [ ] **q003** `AAPL Item 1 en` Where can investors find Apple Inc.'s filings with the U.S. Securities and Exchange Commission?
  > The Company’s Annual Reports on Form 10-K, Quarterly Reports on Form 10-Q, Current Reports on Form 8-K, and amendments to reports filed pursuant to Sections 13(a) and 15(d) of the Securities Exchange Act of 1934, as amended (“Exchange Act”), are filed with the U.S. Securities and Exchange Commission (“SEC”).

- [ ] **q004** `AAPL Item 1 zh` 苹果公司在2024年的净销售额中，通过直接和间接渠道分别占多少比例？
  > During 2024, the Company’s net sales through its direct and indirect distribution channels accounted for 38% and 62%, respectively, of total net sales.

- [ ] **q005** `AAPL Item 1 en` As of September 27, 2025, how many full-time equivalent employees did Apple Inc. have?
  > As of September 27, 2025, the Company had approximately 166,000 full-time equivalent employees.

- [ ] **q006** `AAPL Item 1A zh` 苹果公司面临哪些与组件供应相关的风险？
  > The Company may not be able to extend or renew agreements for the supply of components on similar terms, or at all, and may not be successful in obtaining sufficient quantities from its suppliers in a timely manner, or in identifying and obtaining sufficient quantities from an alternative source.

- [ ] **q007** `AAPL Item 1A zh` 苹果公司认为其安全措施不能提供绝对的安全性，可能会导致哪些后果？
  > But these measures cannot provide absolute security, and losses or unauthorized access to or releases of confidential information occur and could materially adversely affect the Company’s business, reputation, results of operations and financial condition.

- [ ] **q008** `AAPL Item 1A en` What could materially adversely affect Apple Inc.'s ability to recruit and retain highly skilled employees according to the document?
  > If the Company is unable to nurture its culture, it could materially adversely affect the Company’s ability to recruit and retain the highly skilled employees who are critical to its success,

- [ ] **q009** `AAPL Item 1A zh` 苹果公司可能因哪些因素导致其业务受到重大不利影响？
  > Regulatory changes and other actions that materially adversely affect the Company’s business may be announced with little or no advance notice and the Company may not be able to effectively mitigate all adverse impacts from such measures.

- [ ] **q010** `AAPL Item 1A en` What are some potential outcomes that could affect Apple Inc.'s financial condition according to the document?
  > Potential outcomes include financial instability; inability to obtain credit to finance business operations; and insolvency.

- [ ] **q011** `AAPL Item 7 zh` 苹果公司何时开始采用ASU 2025-06？
  > ASU 2025-06 will be effective for the Company in its first quarter of 2029,

- [ ] **q012** `AAPL Item 7 zh` 苹果公司在2025年第二季度发布了哪些新产品？
  > •iPhone 16e
•iPad Air
•iPad
•MacBook Air
•Mac Studio

- [ ] **q013** `AAPL Item 7 en` When did new U.S. tariffs begin to be announced according to Apple Inc.'s 10-K filing?
  > Beginning in the second quarter of 2025, new U.S. Tariffs were announced, including additional tariffs on imports from China, India, Japan, South Korea, Taiwan, Vietnam and the EU, among others.

- [ ] **q014** `AAPL Item 7 zh` 苹果公司在普通业务过程中可能会遇到哪些情况？
  > The Company is subject to various legal proceedings and claims that arise in the ordinary course of business, the outcomes of which are inherently uncertain.

- [ ] **q015** `AAPL Item 7 en` What factors might cause the final outcome of uncertain tax positions to differ from Apple Inc.'s reserves?
  > no assurance can be given that the final outcome of these uncertainties will not be different from that reflected in the Company’s reserves.

- [ ] **q016** `MSFT Item 1 zh` 微软任命的首席财务官何时加入公司？
  > Since joining Microsoft in 2002, Ms. Hood has also held finance-related positions in the Server and Tools Business and the corporate finance organization.

- [ ] **q017** `MSFT Item 1 zh` 微软任命的执行副总裁、策略与转型办公室负责人是谁？
  > Ms. Hogan was appointed Executive Vice President, Office of Strategy and Transformation in March 2025.

- [ ] **q018** `MSFT Item 1 en` What does Microsoft's Intelligent Cloud segment primarily comprise?
  > •Server products and cloud services, including Azure and other cloud services, comprising cloud and AI consumption-based services, GitHub cloud services, Health and Life Sciences cloud services (formerly Nuance Healthcare cloud services), virtual desktop offerings, and other cloud services; and Server products, comprising SQL Server, Windows Server, Visual Studio, System Center, related Client Access Licenses (“CALs”), and other on-premises offerings.

- [ ] **q019** `MSFT Item 1 zh` 微软在哪一年开始在其投资者关系网站上提供年度报告？
  > Our annual report on Form 10-K, quarterly reports on Form 10-Q, current reports on Form 8-K, and any amendments to those reports, as soon as reasonably practicable after we electronically file that material with or furnish it to the Securities and Exchange Commission (“SEC”) at www.sec.gov.

- [ ] **q020** `MSFT Item 1 en` What types of organizations does Microsoft Corp sell its commercial and consumer products and services directly to through digital marketplaces and online stores?
  > We also sell commercial and consumer products and services directly to customers, such as cloud services, search, and gaming, through our digital marketplaces and online stores.

- [ ] **q021** `MSFT Item 1A zh` 微软面临哪些竞争对手？
  > •We are investing in AI across the entire company and infusing AI capabilities into our offerings. AI technology and services are a highly competitive and rapidly evolving market, and new competitors continue to enter the market.

- [ ] **q022** `MSFT Item 1A zh` 微软面临哪些可能对其业务产生不利影响的法律诉讼或索赔情况？
  > We have claims and lawsuits against us that may result in adverse outcomes.

- [ ] **q023** `MSFT Item 1A en` What risks might Microsoft Corp face if its source code leaks?
  > If our source code leaks, we might lose future trade secret protection for that code.

- [ ] **q024** `MSFT Item 1A zh` 微软的哪些因素可能导致其基础设施成本或可用性受到影响？
  > The cost or availability of critical resources necessary to support our infrastructure, including power, networking supplies, servers, graphics processing units, and other components, could be adversely affected by a variety of factors, including supply chain and energy issues, evolving environmental or other regulations, and geopolitical disruptions.

- [ ] **q025** `MSFT Item 1A en` What could result in reputational harm, operational delays, monetary fines, loss of revenue, increased costs, loss of export privileges, or criminal sanctions for Microsoft Corp?
  > Non-compliance with sanctions as well as general ecosystem disruptions could result in reputational harm, operational delays, monetary fines, loss of revenue, increased costs, loss of export privileges, or criminal sanctions, which could adversely affect our business, financial condition, and results of operations.

- [ ] **q026** `MSFT Item 7 zh` 微软截至2026年6月30日的现金、现金等价物和短期投资总额是多少？
  > Cash, cash equivalents, and short-term investments totaled $76.8 billion and $94.6 billion as of June 30, 2026 and 2025, respectively.

- [ ] **q027** `MSFT Item 7 zh` 微软在2025财年第一季度更新了哪些关键指标？
  > In the first quarter of fiscal year 2025, we made updates to our metrics in connection with the segment changes described above. These changes align our metrics with how we manage and monitor certain businesses. The key change was bringing the commercial components of Microsoft 365 together and creating a new Microsoft 365 Commercial cloud revenue growth metric.

- [ ] **q028** `MSFT Item 7 en` What was removed as a metric in the first quarter of fiscal year 2026?
  > Microsoft 365 Consumer subscribers was removed as a metric.

- [ ] **q029** `MSFT Item 7 zh` 微软在2026财年云业务收入是多少？
  > Microsoft Cloud revenue increased 27% to $214.4 billion.

- [ ] **q030** `MSFT Item 7 en` How does Microsoft Corp's international operations impact its reported financials?
  > Our international operations provide a significant portion of our total revenue and expenses.

- [ ] **q031** `NVDA Item 1 zh` 英伟达在2024年5月发布了哪些与环境影响相关的指标？
  > In May 2024, we published metrics related to our environmental impact for fiscal year 2024.

- [ ] **q032** `NVDA Item 1 zh` 英伟达的自动驾驶平台DRIVE Hyperion包括哪些组成部分？
  > This platform consists of development infrastructure, high-performance, energy efficient DRIVE AGX computing hardware
running an in-vehicle operating system (DRIVE OS), a reference sensor set that supports full self-driving capability as well as an open, modular DRIVE software platform for autonomous driving, mapping, and parking services, and intelligent in-vehicle experiences.

- [ ] **q033** `NVDA Item 1 en` What significant event marked the 'Big Bang' moment of AI according to NVIDIA?
  > In 2012, the AlexNet neural network, trained on NVIDIA GPUs, won the ImageNet computer image recognition competition, marking the “Big Bang” moment of AI.

- [ ] **q034** `NVDA Item 1 zh` 英伟达提到美国政府可能对其产品或运营施加的新限制可能会对哪些方面产生重大影响？
  > may impose new restrictions on our products or operations and/or add license requirements that could have a material impact on our business, operating results, and financial condition.

- [ ] **q035** `NVDA Item 1 en` What was the financial impact of the USG's export licensing requirements on Nvidia Corp for its H20 products?
  > As a result of these requirements, we incurred a $4.5 billion charge in the first quarter of fiscal year 2026 associated with H20 for excess inventory and purchase obligations, as the demand for H20 products diminished.

- [ ] **q036** `NVDA Item 1A zh` 英伟达的产品供应与需求不匹配可能导致什么后果？
  > Significant mismatches between supply and demand have varied across our market platforms, resulted in both product shortages and excess inventory, significantly harmed our financial results and could reoccur.

- [ ] **q037** `NVDA Item 1A zh` 英伟达在中国的数据处理和本地化要求方面可能面临哪些风险？
  > Compliance with these requirements, including CAC assessments and any deemed failures of such assessments, could cause us to incur liability, prevent us from using data collected in China or impact our ability to transfer data outside of China.

- [ ] **q038** `NVDA Item 1A en` What could negatively impact Nvidia Corp's retail prices for GPUs and reduce demand for new GPUs according to the document?
  > This has created and may in the future create increased aftermarket sales of our GPUs, which could negatively impact retail prices for our GPUs and reduce demand for our new GPUs.

- [ ] **q039** `NVDA Item 1A zh` 英伟达的反收购条款可能对谁产生影响？
  > The anti-takeover provisions of the Delaware General Corporation Law may discourage, delay, or prevent a change in control.

- [ ] **q040** `NVDA Item 1A en` What types of entities are expected to continue engaging in cyber-attacks against Nvidia Corp?
  > Additionally, some actors are using AI technology to launch more automated, targeted and coordinated attacks.

- [ ] **q041** `NVDA Item 7 zh` 英伟达在2025财年来自间接客户的收入占比是多少？
  > For fiscal year 2025, an indirect customer which primarily purchases our products through system integrators and distributors, including through Direct Customer B, is estimated to represent 10% or more of total revenue,

- [ ] **q042** `NVDA Item 7 zh` 英伟达在2026财年因研发费用增加了多少百分比？
  > Research and development $ 18,497 $ 12,914 $ 5,583 43 %

- [ ] **q043** `NVDA Item 7 en` What was NVIDIA Corp's dividend payment to shareholders in fiscal year 2026?
  > In fiscal year 2026, we paid cash dividends to our shareholders of $974 million.

- [ ] **q044** `NVDA Item 7 zh` 英伟达的数据中心计算产品引入频率是多少？
  > We continue to execute Data Center compute product introductions, bringing new advanced architectures on a one-year product cadence,

- [ ] **q045** `NVDA Item 7 en` What factors might lead to excess or obsolete inventory according to NVIDIA Corp's 10-K filing?
  > Situations that may result in excess or obsolete inventory or excess product purchase commitments include changes in business and economic conditions, changes in market conditions, sudden and significant decreases in demand for our products, including potential cancellation or deferral of customer purchase orders, inventory obsolescence because of changing technology and customer requirements, new product introductions resulting in less demand for existing products or inconsistent spikes in demand, failure to estimate customer demand properly, ordering in advance of historical lead-times, government regulations and the impact of changes in future demand, or increase in demand for competitive products, including competitive actions.
