
function [fitnessBestX,bestX,Convergence_curve,Gc,Cr,dg]=TSDE-SSA(SearchAgents_no,Gmax,lb,ub,dim,fobj)

% 1.shade初始化参数
H=SearchAgents_no; % 记忆容量---一共多少个个体，dim是个体中的变量数
MCR = 0.5*ones(H,1);
MF = 0.5*ones(H,1);

% 2.DSSA初始化参数
% Gc = 5.9; % 滑翔常数
% Cr = 0.5; % 交叉率
% dg = 0.8; % 随机滑翔距离
% Pdp = 0.3; % 捕食者存在的概率


Gc = 1.9; % 滑翔常数
Cr = 0.5; % 交叉率
dg = 0.8; % 随机滑翔距离
Pdp = 0.1; % 捕食者存在的概率

% 3.shade参数自适应的设置
A=[]; % 外部存档 淘汰解
B = [];% 淘汰解 成功解 适应度 算权重

% 4.初始化种群
x = repmat(lb, SearchAgents_no, 1) + rand(SearchAgents_no, dim) .* (repmat(ub - lb, SearchAgents_no, 1));
fitness = zeros(1,SearchAgents_no);
for i=1:SearchAgents_no
    fitness(i) = fobj(x(i,:));
end


q=1; % 当前单元
G=0;

% 主迭代
while G<Gmax
    G_ceshi= 0.935;   %分阶段比例
    %G_ceshi= 1;   %分阶段比例
    
    
    % 第一阶段----差分算法
    if  (G/Gmax) < G_ceshi
        %1.shade参数设置
        %[~,I]=sort(fitness);
        SCR=[];
        SF=[];
        B=[];
        %1--------------------------------------------------------------------------------------------------------1
        for i=1:SearchAgents_no
            r=randi(H); % 随机选一个存档，从外部存档中随机选择一个个体。
            CR(i)=normrnd(MCR(r),0.1); % 从正态分布中生成交叉率CR。
            CR(i)=max(0,CR(i));
            CR(i)=min(1,CR(i));
            F(i)=cauchyrnd(MF(r),0.1); % 从Cauchy分布中生成缩放因子F
            F(i)=min(1,F(i));
            while(F(i)<=0) %% 如果F<=0则重新生成
                F(i)=cauchyrnd(MF(r),0.1);
                F(i)=min(1,F(i));
            end
            
            % ①变异
            [~,indx_1] = min(fitness);
            A1 = randperm(SearchAgents_no);
            A1(A1 == i) = [];
            a = A1(1);
            b = A1(2);
            c = A1(3);
            d = A1(4);
            e = A1(5);
            f = A1(6);
            g = A1(7);
            %v(i,:)=x(i,:)+F(i)*(x(I(temp1),:)-x(i,:))+F(i)*(x(r1,:)-S(r2,:));
            x_f = rand;
            %x_f =0.5 + (1-0.5)*rand;
            %x_f =0.8 + (1-0.8)*rand;
            
            % shade中的策略，这个最后没用
            %v(i,:) =x_f.*(x(i,:)+F(i)*(x(I(temp1),:)-x(i,:))+F(i)*(x(r1,:)-S(r2,:))) + (1-x_f).*(x(indx_1,:)+F(i)*(x(a,:)-x(b,:)) +F(i)*(x(c,:)- x(d,:)));
           
            % ce_de的策略
            v(i,:) =x_f.*(x(indx_1,:)+F(i)*(x(a,:)-x(b,:)) +F(i)*(x(c,:)- x(d,:)))+(1-x_f).*( x(e,:)+F(i)*(x(f,:)- x(g,:))); 
            
            
            % ---测试DE/rand/1
            %v(i,:) =x(a,:)-x(b,:)+0.5.*(x(b,:)-x(c,:));
            
            % 保证变异后的解在边界范围内
            jrand = floor(rand*dim)+1;  % % 随机选择一个维度进行交叉
            for j=1:dim
                % 范围规约
                if  v(i,j)>ub(j)
                    v(i,j)=max(lb(j),2*ub(j)-v(i,j));
                end
                if  v(i,j)<lb(j)
                    v(i,j)=min(ub(j),2*lb(j)-v(i,j));
                end
                % 交叉
                if (rand<CR(i))||(j==jrand)
                    newx(i,j)=v(i,j);
                else
                    newx(i,j)=x(i,j);
                end
            end
            fnew(i)=fobj(newx(i,:));
            % 选择---有淘汰解 更新外部存档----选择与存档
            if fnew(i)<fitness(i)
                B=[B;fnew(i) fitness(i)];
                SCR=[SCR;CR(i)];
                SF=[SF;F(i)];
                x(i,:)=newx(i,:);
                fitness(i)=fnew(i);
            end
        end
        %1--------------------------------------------------------------------------------------------------------1
        % 更新历史记忆
        if isempty(SCR) &&  isempty(SF)
        else
            % 算权重
            sumf=0;
            b = abs(B(:,2) - B(:,1)); %取这个差值的绝对值
            sumf=sum(b);
            w=b./sumf;
            MCR(q)=sum(w.*SCR);
            MF(q)=sum(w.*(SF.^2))/sum(w.*SF);
            q=q+1;
            if q>H
                q=1;
            end
        end
        G=G+1;
        [fitnessBestX,indx] = min(fitness);
        bestX = x(indx,:);
        Convergence_curve(G) = fitnessBestX;
    
    % 第二阶段----松鼠差分    
    else
        %2----------------------------------------------------------------------------------------------------------2
        if (G/Gmax) == G_ceshi
            [~,Sort_index]=sort(fitness); % 按适应度排序
            Pos_hickory= x(Sort_index(1),:); % best solution (hickory tree) 适应度最好的松鼠（榛树）
            Pos_acorn= x(Sort_index(2:5),:); % acorn tree 次优松鼠的位置（橡树）
            Pos_normal= x(Sort_index(5:end),:); % normal tree 普通树上的松鼠
            L=size(Pos_normal,1); % 计算普通树上松鼠的数量
            L1=randperm(L); % 随机打乱索引
            Pnormal_1=Pos_normal(L1(1:end-10),:); % 将普通树松鼠分成两部分
            Pnormal_2=Pos_normal(L1(end-10+1:end),:); % 将普通树松鼠分成两部分
            
            %Convergence_curve(1)=Sorted_fitness(1); % 将第一代最优适应度值赋给收敛曲线
        end
        
        %自适应参数策略（G<Gmax）
        current_gen = G-G_ceshi*Gmax;
        max_gen = Gmax-Gmax*G_ceshi;
        
        
        % 1.动态调整滑翔常数Gc
        alpha = 0.45;  % 调整因子
        Gc = Gc*(1-alpha*(current_gen / max_gen));  % 随着迭代增加Gc的减小 % 随着迭代增加Gc的减小
        
        
        % 2.动态调整交叉率Cr
        if current_gen < max_gen / 2
            Cr = 0.5+(0.9-0.5)*(current_gen/(max_gen/2));  % 在前半段增大交叉率
        else
            Cr = 0.7-(0.7-0.5)*((current_gen-max_gen/2)/(max_gen/2));  % 后半段减小交叉率
        end
        
        % 3.动态调整滑翔距离dg
        alpha_2 = 0.4;  % 调整因子
        dg = dg*(1-alpha_2*(current_gen/max_gen));  % 随着迭代次数的增加，减少滑翔距离
       
        
        
        Pos_avg=mean(x,1); % 计算当前种群中所有松鼠位置的平均值
        Pacorn_tree=[]; % 初始化橡树上的新松鼠位置
        Pnormal_1_tree=[]; % 初始化普通树上第一部分松鼠的新位置
        Pnormal_2_tree=[]; % 初始化普通树上第二部分松鼠的新位置

        % 更新橡树上的松鼠位置
        for i=1:3
            if rand>Pdp
                Pacorn_tree(i,:)=Pos_acorn(i,:)+dg*Gc*(Pos_hickory-Pos_acorn(i,:)-Pos_avg);  %Eq(1) 更新松鼠的位置
            else
                Xrand=initialization(1,dim,ub,lb); % 如果遇到捕食者，随机生成新位置
                Pacorn_tree(i,:)=Xrand-rand(1,dim).*abs(Xrand-2*rand*Pos_acorn(i,:)); % 生成随机新位置
            end

            % Crossover 交叉操作
            Xacorn_tree=[]; 
            Jrand=randi([1,dim],1);        
            for k=1:dim
                if ((k==Jrand)||(rand<=Cr)) % 交叉操作，随机选择位置或者保留原位置
                    Xacorn_tree(1,k)=Pacorn_tree(i,k);
                else
                    Xacorn_tree(1,k)=Pos_acorn(i,k);
                end
            end
            % 如果交叉后的松鼠位置适应度更好，则更新
            if fobj(Xacorn_tree) < fobj(Pacorn_tree(i,:))
                Pacorn_tree(i,:)=Xacorn_tree;
            end  
        end
        % 更新普通树上的松鼠位置
        for i=1:size(Pnormal_1,1)
            if rand>Pdp
                k=randi(3,1); % 随机选择一个位置
                Pnormal_1_tree(i,:)=Pnormal_1(i,:)+dg*Gc*(Pos_acorn(k,:)-Pnormal_1(i,:));   %Eq(3)
            else
                Xrand=initialization(1,dim,ub,lb); % 如果遇到捕食者，随机生成新位置
                Pnormal_1_tree(i,:)=Xrand-rand(1,dim).*abs(Xrand-2*rand*Pnormal_1(i,:)); % 生成随机新位置
            end
            % Crossover 交叉操作
            Yat=[]; 
            Jrand=randi([1,dim],1);        
            for k=1:dim
                if ((k==Jrand)||(rand<=Cr))    %Eq(5) 
                    Yat(1,k)=Pnormal_1_tree(i,k);
                else
                    Yat(1,k)=Pnormal_1(i,k);
                end
            end
            % 如果交叉后的松鼠位置适应度更好，则更新
            if fobj(Yat)<fobj(Pnormal_1_tree(i,:))
                Pnormal_1_tree(i,:)=Yat;
            end  
        end
        
        % 更新第二部分普通树上的松鼠位置
        for i=1:size(Pnormal_2,1)
            if rand>Pdp
                Pnormal_2_tree(i,:)=Pnormal_2(i,:)+dg*Gc*(Pos_hickory-Pnormal_2(i,:));   %Eq(4)
            else
                Xrand=initialization(1,dim,ub,lb); % 如果遇到捕食者，随机生成新位置
                Pnormal_2_tree(i,:)=Xrand-rand*abs(Xrand-2*rand*Pnormal_2(i,:)); 
            end 
            % Crossover 交叉操作
            Zat=[]; 
            Jrand=randi([1,dim],1);        
            for k=1:dim
                if ((k==Jrand)||(rand<=Cr))   %Eq(5) 
                    Zat(1,k)=Pnormal_2_tree(i,k);
                else
                    Zat(1,k)=Pnormal_2(i,k);
                end
            end
            % 如果交叉后的松鼠位置适应度更好，则更新
            if fobj(Zat)<fobj(Pnormal_2_tree(i,:))
                Pnormal_2_tree(i,:)=Zat;
            end  
        end

        
        % 更新松鼠位置的集合
        Pnt=[Pnormal_1_tree; Pnormal_2_tree];
        Ph1=Pos_hickory+dg*Gc*(Pos_hickory-mean(Pos_acorn,1));   %Eq(6)

        % 如果新的位置更优，则更新榛树的松鼠位置
        if fobj(Ph1)<fobj(Pos_hickory)
            Pos_hickory=Ph1;
        end
        % 更新新的松鼠位置集合
        Pnew=[Pos_hickory; Pacorn_tree; Pnt];  
        FTnew=[]; % 初始化新的适应度值
        % 更新整个种群的适应度和位置
        
        for i=1:SearchAgents_no    
            FTnew(i)= fobj(Pnew(i,:)); % 计算新的适应度
            if FTnew(i)<fitness(i) % 如果新的适应度更好，则更新松鼠位置
                fitness(i)=FTnew(i);
                x(i,:)=Pnew(i,:);
            else
                x(i,:)=x(i,:); % 否则保留原位置
                fitness(i)=fitness(i); % 保持原适应度
            end
        end
    
    % 重新划分松鼠差分种群
    [~,Sort_index]=sort(fitness);
    Pos_hickory = sort(x(Sort_index(1),:),2);
    %更新了橡子树中松鼠的位置
    Pos_acorn= x(Sort_index(2:4),:);
    %更新了松鼠在普通树中的位置
    Pos_normal=x(Sort_index(5:end),:);
    L=size(Pos_normal,1);
    L1=randperm(L);
    Pnormal_1=Pos_normal(L1(1:end-10),:);
    Pnormal_2=Pos_normal(L1(end-10+1:end),:);
 
    
        
    G=G+1;
    [fitnessBestX,indx] = min(fitness);
    bestX = x(indx,:);
    Convergence_curve(G) = fitnessBestX;
    %2------------------------------------------------------------------------------------------------
    end

    
end




